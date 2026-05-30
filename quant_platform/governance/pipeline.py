"""
Formal Research → Live Pipeline.

Stage gate promotion with explicit pass/fail criteria at each stage.

Pipeline
────────
  1. Research         — Strategy developed, code written
  2. Backtesting      — Strategy Lab: baseline + WFO + Monte Carlo
  3. Paper Trading    — Live paper broker, minimum N days evaluation
  4. Approved         — Stage-gate review passed, awaiting deployment decision
  5. Live (Limited)   — 1–5% capital allocation, extended monitoring
  6. Live (Full)      — Full allocation per risk budget

Criteria per stage
──────────────────
  Backtest → Paper:
    • WFO OOS Sharpe ≥ 0.5
    • Max drawdown ≤ 20%
    • Minimum 50 trades
    • Not statistically overfit (IS/OOS degradation ≤ 50%)

  Paper → Approved:
    • Paper Sharpe ≥ 0.4 (lower threshold — less history)
    • Paper return > 0
    • No large single-day loss (> 3%)
    • Minimum 21 trading days

  Approved → Live:
    • Manual sign-off (PM / risk officer)
    • Max allocation set in lifecycle record
"""

import logging
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..core import database
from .strategy_governor import GovernanceState, StrategyGovernor, StrategyStatus

logger = logging.getLogger(__name__)


@dataclass
class StageGateResult:
    passed: bool
    criteria_results: list[tuple[str, bool, str]]   # (criterion, passed, detail)
    overall_notes: str

    def print_summary(self, strategy_id: str, stage: str) -> None:
        print(f"\n{'='*60}")
        print(f"  STAGE GATE: {stage.upper()} — {strategy_id}")
        print(f"  Result: {'✓ PASSED' if self.passed else '✗ FAILED'}")
        print(f"  {'-'*56}")
        for criterion, ok, detail in self.criteria_results:
            icon = "✓" if ok else "✗"
            print(f"  {icon} {criterion:<35} {detail}")
        if self.overall_notes:
            print(f"\n  Notes: {self.overall_notes}")
        print(f"{'='*60}\n")


class ResearchPipeline:
    def __init__(self, config: dict, governor: StrategyGovernor | None = None) -> None:
        self.cfg = config
        self.governor = governor or StrategyGovernor(config)
        self.validation_cfg = config.get("research", {}).get("validation", {})

    # ── Stage 1 → 2: Promote to backtesting ──────────────────────────────────

    def start_backtesting(self, strategy_id: str) -> GovernanceState:
        return self.governor.promote_to_backtesting(strategy_id)

    # ── Stage 2 → 3: Evaluate backtest result ────────────────────────────────

    def evaluate_backtest(
        self,
        strategy_id: str,
        wfo_result: dict,
        baseline_result: dict,
    ) -> StageGateResult:
        """
        Parameters
        ----------
        wfo_result      : output of WFOResult.to_dict()
        baseline_result : output of BacktestResult.to_dict()
        """
        criteria: list[tuple[str, bool, str]] = []

        # ── Criterion 1: OOS Sharpe ───────────────────────────────────────────
        min_sharpe = self.validation_cfg.get("min_sharpe", 0.50)
        oos_metrics = wfo_result.get("oos_metrics", {})
        oos_sharpe = oos_metrics.get("sharpe", 0.0)
        ok = oos_sharpe >= min_sharpe
        criteria.append(("OOS Sharpe ≥ {:.2f}".format(min_sharpe), ok,
                          f"actual={oos_sharpe:.3f}"))

        # ── Criterion 2: Drawdown ─────────────────────────────────────────────
        max_dd_limit = self.validation_cfg.get("max_drawdown", 0.20)
        oos_dd = abs(oos_metrics.get("max_drawdown", -1.0))
        ok = oos_dd <= max_dd_limit
        criteria.append(("OOS max drawdown ≤ {:.0f}%".format(max_dd_limit * 100), ok,
                          f"actual={oos_dd*100:.1f}%"))

        # ── Criterion 3: Minimum trades ───────────────────────────────────────
        min_trades = self.validation_cfg.get("min_trades", 50)
        n_trades = oos_metrics.get("total_trades", 0)
        ok = n_trades >= min_trades
        criteria.append((f"OOS trades ≥ {min_trades}", ok, f"actual={n_trades}"))

        # ── Criterion 4: IS/OOS degradation ──────────────────────────────────
        degradation = wfo_result.get("mean_sharpe_degradation", 0.0)
        min_deg = self.validation_cfg.get("min_oos_to_is_sharpe", 0.50)
        ok = degradation >= min_deg
        criteria.append(("IS/OOS degradation ≥ {:.2f}".format(min_deg), ok,
                          f"actual={degradation:.2f}"))

        # ── Criterion 5: WFO validation ───────────────────────────────────────
        wfo_passes = wfo_result.get("passes_validation", False)
        criteria.append(("WFO overall validation", wfo_passes, ""))

        passed = all(c[1] for c in criteria)
        notes = "Promote to paper trading" if passed else \
                "Return to research — " + "; ".join(c[0] for c in criteria if not c[1])

        result = StageGateResult(passed=passed, criteria_results=criteria, overall_notes=notes)
        result.print_summary(strategy_id, "Backtest → Paper")

        self.governor.promote_after_backtest(strategy_id, passed=passed, notes=notes)
        return result

    # ── Stage 3: Start paper trading ─────────────────────────────────────────

    def start_paper_run(self, strategy_id: str, starting_capital: float) -> str:
        state = self.governor._load_state(strategy_id)
        if state.status != StrategyStatus.PAPER:
            raise ValueError(f"Strategy must be in PAPER status (current: {state.status})")
        run_id = database.create_paper_run(strategy_id, starting_capital)
        logger.info("Paper trading run started — %s (run_id=%s)", strategy_id, run_id)
        return run_id

    # ── Stage 3 → 4: Evaluate paper trading ──────────────────────────────────

    def evaluate_paper_run(
        self,
        strategy_id: str,
        run_id: str,
        paper_equity: pd.Series,       # daily NAV during paper period
        trades: list[dict],
    ) -> StageGateResult:
        from ..research.metrics import compute_metrics

        min_days = self.cfg.get("governance", {}).get("paper_min_days", 21)
        metrics = compute_metrics(paper_equity, trades)
        criteria: list[tuple[str, bool, str]] = []

        # Days
        n_days = len(paper_equity)
        ok = n_days >= min_days
        criteria.append((f"Min {min_days} trading days", ok, f"actual={n_days}"))

        # Return positive
        ok = metrics.total_return > 0
        criteria.append(("Positive paper return", ok,
                          f"actual={metrics.total_return*100:.1f}%"))

        # Sharpe ≥ 0.4
        ok = metrics.sharpe >= 0.40
        criteria.append(("Paper Sharpe ≥ 0.40", ok, f"actual={metrics.sharpe:.2f}"))

        # No catastrophic day
        if len(paper_equity) > 1:
            daily_ret = paper_equity.pct_change().dropna()
            worst_day = float(daily_ret.min())
            ok = worst_day > -0.03
        else:
            worst_day = 0.0
            ok = True
        criteria.append(("No single day > -3%", ok, f"worst={worst_day*100:.2f}%"))

        passed = all(c[1] for c in criteria)
        ending_capital = float(paper_equity.iloc[-1])
        notes = "Approved for live deployment" if passed else \
                "Extended paper period required — " + "; ".join(c[0] for c in criteria if not c[1])

        database.complete_paper_run(
            run_id=run_id,
            ending_capital=ending_capital,
            metrics=metrics.to_dict(),
            decision="approve" if passed else "reject",
            rejection_reason="" if passed else notes,
        )

        result = StageGateResult(passed=passed, criteria_results=criteria, overall_notes=notes)
        result.print_summary(strategy_id, "Paper → Approved")

        self.governor.promote_after_paper(strategy_id, passed=passed, notes=notes)
        return result

    # ── Stage 4 → 5: Deploy live ─────────────────────────────────────────────

    def deploy_live(self, strategy_id: str, allocation_pct: float,
                    by: str = "portfolio_manager") -> GovernanceState:
        logger.info("Deploying strategy %s live — %.1f%% allocation (by %s)",
                    strategy_id, allocation_pct * 100, by)
        return self.governor.go_live(strategy_id, allocation_pct=allocation_pct, by=by)

    # ── Pipeline status ───────────────────────────────────────────────────────

    def pipeline_status(self) -> dict:
        governor_report = self.governor.status_report()
        paper_runs = database.get_all_lifecycles(status=StrategyStatus.PAPER.value)
        return {
            **governor_report,
            "active_paper_runs": len(paper_runs),
        }
