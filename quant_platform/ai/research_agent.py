"""
AI Strategy Discovery Agent.

Uses Claude to:
  1. Generate novel strategy hypotheses from market intuition.
  2. Translate hypotheses into executable strategy code (as config dicts).
  3. Auto-backtest each hypothesis via StrategyLab.
  4. Reject overfit candidates using IS/OOS Sharpe degradation.
  5. Return a ranked list of validated strategy ideas.

The agent does NOT generate and execute arbitrary Python code.
Instead it produces structured strategy parameter configs that are
applied to the registered BaseStrategy subclasses.
"""

import json
import logging
import textwrap
from dataclasses import dataclass

import anthropic
from anthropic.types import TextBlock

from ..research.strategy_lab import StrategyLab
from ..strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = textwrap.dedent("""
    You are a senior quantitative researcher at a systematic hedge fund.
    Your job is to generate novel, testable trading strategy hypotheses
    based on well-established empirical market anomalies.

    Rules:
    - Base ideas on documented academic factors (momentum, value, mean-reversion, volatility, etc.)
    - Do NOT suggest strategies that require exotic data (satellite, credit card, etc.)
    - Each hypothesis must be expressible as parameter overrides on a named strategy type
    - Be concise — one idea per hypothesis
    - Think about robustness: prefer strategies with economic intuition over pure data mining

    Output format (JSON array):
    [
      {
        "name": "strategy_name",
        "type": "rsi_mean_reversion",   // must match a registered strategy
        "hypothesis": "one-sentence economic rationale",
        "params": { "rsi_period": 14, "oversold": 25, "overbought": 75 },
        "expected_edge": "brief explanation of why this should work"
      }
    ]
""")


@dataclass
class StrategyHypothesis:
    name: str
    strategy_type: str
    hypothesis: str
    params: dict
    expected_edge: str


@dataclass
class ResearchResult:
    hypothesis: StrategyHypothesis
    backtest_summary: dict
    wfo_summary: dict
    verdict: str            # 'APPROVED' | 'REJECTED'
    rejection_reasons: list[str]
    overall_score: float    # composite of OOS Sharpe + CAGR


class AIResearchAgent:
    def __init__(
        self,
        config: dict,
        strategy_registry: dict[str, type[BaseStrategy]],
        lab: StrategyLab,
    ) -> None:
        self.cfg = config.get("ai", {})
        self.model = self.cfg.get("model", "claude-opus-4-8")
        self.max_hypotheses = self.cfg.get("max_hypotheses_per_session", 5)
        self.deploy_threshold = self.cfg.get("deploy_sharpe_threshold", 0.70)
        self.registry = strategy_registry
        self.lab = lab
        self.client = anthropic.Anthropic()

    # ── Public API ────────────────────────────────────────────────────────────

    def discover(
        self,
        symbols: list[str],
        market_context: str = "",
        days: int = 756,
    ) -> list[ResearchResult]:
        """
        Full discovery cycle:
          1. Ask Claude for strategy hypotheses.
          2. Backtest + WFO each one.
          3. Return ranked, validated results.
        """
        logger.info("AI discovery session: model=%s  universe=%d symbols", self.model, len(symbols))

        hypotheses = self._generate_hypotheses(market_context)
        if not hypotheses:
            logger.warning("No hypotheses generated")
            return []

        data = self.lab.fetch_data(symbols, days=days)
        if not data:
            raise RuntimeError("Failed to fetch market data for AI research")

        results: list[ResearchResult] = []
        for h in hypotheses[:self.max_hypotheses]:
            strategy_class = self.registry.get(h.strategy_type)
            if strategy_class is None:
                logger.warning("Unknown strategy type: %s", h.strategy_type)
                continue

            logger.info("Testing hypothesis: %s (%s)", h.name, h.strategy_type)
            result = self._evaluate_hypothesis(h, strategy_class, data)
            results.append(result)
            logger.info("  → %s  score=%.3f", result.verdict, result.overall_score)

        results.sort(key=lambda r: -r.overall_score)
        self._print_discovery_report(results)
        return results

    def explain_strategy(self, backtest_result: dict) -> str:
        """Ask Claude to explain why a strategy did or didn't work."""
        prompt = (
            f"Given this backtest result, explain in 2-3 sentences "
            f"why the strategy performed this way and what risks it carries:\n\n"
            f"{json.dumps(backtest_result, indent=2)}"
        )
        message = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return next((b.text for b in message.content if isinstance(b, TextBlock)), "")

    # ── Hypothesis generation ─────────────────────────────────────────────────

    def _generate_hypotheses(self, context: str) -> list[StrategyHypothesis]:
        user_prompt = (
            f"Generate {self.max_hypotheses} diverse trading strategy hypotheses "
            f"for US equities. Available strategy types: {list(self.registry.keys())}.\n"
        )
        if context:
            user_prompt += f"\nMarket context: {context}"

        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = next((b.text for b in message.content if isinstance(b, TextBlock)), "")
            # Extract JSON array from response
            start = text.find("[")
            end = text.rfind("]") + 1
            if start == -1 or end == 0:
                logger.error("No JSON array in AI response")
                return []
            raw = json.loads(text[start:end])
            return [
                StrategyHypothesis(
                    name=h.get("name", "unnamed"),
                    strategy_type=h.get("type", ""),
                    hypothesis=h.get("hypothesis", ""),
                    params=h.get("params", {}),
                    expected_edge=h.get("expected_edge", ""),
                )
                for h in raw
            ]
        except (json.JSONDecodeError, Exception) as e:
            logger.error("Failed to parse AI hypotheses: %s", e)
            return []

    # ── Hypothesis evaluation ─────────────────────────────────────────────────

    def _evaluate_hypothesis(
        self,
        h: StrategyHypothesis,
        strategy_class: type[BaseStrategy],
        data: dict,
    ) -> ResearchResult:
        rejection_reasons: list[str] = []

        # Baseline backtest
        try:
            bt_result = self.lab.backtest(strategy_class, data, params=h.params)
            backtest_summary = bt_result.to_dict()
            if not bt_result.is_valid:
                rejection_reasons.extend(bt_result.validation_notes)
        except Exception as e:
            return ResearchResult(
                hypothesis=h, backtest_summary={}, wfo_summary={},
                verdict="REJECTED", rejection_reasons=[str(e)], overall_score=0.0,
            )

        # Walk-forward validation
        try:
            wfo = self.lab.walk_forward(strategy_class, data, base_params=h.params)
            wfo_summary = wfo.to_dict()
            if not wfo.passes_validation:
                rejection_reasons.extend(wfo.notes)
        except Exception as e:
            logger.warning("WFO failed for %s: %s", h.name, e)
            wfo_summary = {"error": str(e)}

        passes = len(rejection_reasons) == 0
        oos_sharpe = wfo_summary.get("oos_metrics", {}).get("sharpe", 0.0)
        oos_cagr = wfo_summary.get("oos_metrics", {}).get("cagr", 0.0)
        score = oos_sharpe * 0.6 + oos_cagr * 0.4 if passes else 0.0

        return ResearchResult(
            hypothesis=h,
            backtest_summary=backtest_summary,
            wfo_summary=wfo_summary,
            verdict="APPROVED" if passes and oos_sharpe >= self.deploy_threshold else "REJECTED",
            rejection_reasons=rejection_reasons,
            overall_score=score,
        )

    # ── Reporting ─────────────────────────────────────────────────────────────

    def _print_discovery_report(self, results: list[ResearchResult]) -> None:
        approved = [r for r in results if r.verdict == "APPROVED"]
        print("\n" + "=" * 65)
        print(f"  AI STRATEGY DISCOVERY — {len(results)} tested, {len(approved)} approved")
        print("=" * 65)
        for i, r in enumerate(results, 1):
            oos_m = r.wfo_summary.get("oos_metrics", {})
            print(f"  {i}. [{r.verdict:<8}] {r.hypothesis.name}")
            print(f"       Type: {r.hypothesis.strategy_type}  "
                  f"OOS Sharpe: {oos_m.get('sharpe', 0):.2f}  "
                  f"Score: {r.overall_score:.3f}")
            if r.rejection_reasons:
                print(f"       Reason: {r.rejection_reasons[0]}")
        print("=" * 65 + "\n")
