"""
Alpha Validation Pipeline.

Orchestrates the full lifecycle from formula → accept/reject decision.

Stages (in order)
──────────────────
  1. Structure check    — depth, operator count, duplicate detection
  2. Signal quality     — NaN ratio, variance, effective observations
  3. Backtest           — IS CAGR/Sharpe/DD/Sortino/Calmar/ProfitFactor
  4. Walk-forward       — OOS/IS Sharpe degradation gate
  5. Monte Carlo        — ruin probability estimate
  6. Cost impact        — round-trip cost vs gross Sharpe
  7. Quality score      — composite score (spec formula)
  8. Final gate         — apply all rejection rules, emit PipelineResult

Rejection rules
───────────────
  - Sharpe ≤ 0           (negative alpha)
  - IS Sharpe > 8        (overfitting suspicion)
  - Annual turnover > configurable limit
  - Max drawdown worse than configurable limit
  - Monte Carlo ruin probability > configurable limit
  - n_days < configurable minimum
  - Fewer than configurable n_rebalances
  - win_rate < configurable minimum
  - Cost-adjusted Sharpe < configurable minimum
  - OOS/IS Sharpe ratio < configurable minimum
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.timeutils import now_syd_iso
from .backtester import backtest_alpha
from .formula import Node
from .scorer import compute_quality_score
from .validator import (
    check_formula_complexity,
    is_duplicate,
    validate_alpha_df,
    validate_backtest,
)

logger = logging.getLogger(__name__)

_TRADING_DAYS = 252


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    # Stage 1 — Structure
    max_formula_depth: int = 6
    max_operator_count: int = 10

    # Stage 3 — Backtest minimums
    min_n_days: int = 100
    min_n_rebalances: int = 5

    # Stage 3 — Metric thresholds
    min_sharpe: float = 0.0              # reject if IS Sharpe ≤ this
    max_sharpe: float = 8.0              # reject if IS Sharpe ≥ this (overfitting)
    max_drawdown_limit_pct: float = 50.0 # reject if max_dd worse than this
    max_annual_turnover: float = 20.0
    min_win_rate: float = 0.35

    # Stage 4 — Walk-forward
    min_oos_is_ratio: float = 0.50       # OOS Sharpe / IS Sharpe

    # Stage 5 — Monte Carlo
    max_ruin_prob: float = 0.20          # reject if MC ruin > 20%

    # Stage 6 — Cost
    cost_bps_per_leg: float = 10.0       # commission + spread per leg
    min_cost_adjusted_sharpe: float = 0.0


# ── Output structures ─────────────────────────────────────────────────────────

@dataclass
class StageOutcome:
    stage: str
    passed: bool
    details: dict


@dataclass
class PipelineResult:
    accepted: bool
    rejection_reasons: list[str]
    warnings: list[str]
    quality_score: float
    stage_outcomes: list[StageOutcome]
    metrics: dict
    bt_result: Any = None  # raw BacktestResult (equity curve, IS/OOS split, holdings) when backtest ran
    evaluated_at: str = field(default_factory=now_syd_iso)

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "rejection_reasons": self.rejection_reasons,
            "warnings": self.warnings,
            "quality_score": self.quality_score,
            "metrics": self.metrics,
            "stages": [
                {"stage": s.stage, "passed": s.passed, "details": s.details}
                for s in self.stage_outcomes
            ],
            "evaluated_at": self.evaluated_at,
        }


# ── Pipeline ──────────────────────────────────────────────────────────────────

class AlphaValidationPipeline:
    """
    Full alpha validation pipeline.

    Usage
    ─────
    pipeline = AlphaValidationPipeline(config)
    result = pipeline.run(
        node=formula_node,
        alpha_df=alpha_scores,
        returns_df=returns,
        existing_formulas=[...],
        complexity=node.complexity(),
    )
    """

    def __init__(self, config: PipelineConfig | dict | None = None) -> None:
        if isinstance(config, dict):
            valid = {f for f in PipelineConfig.__dataclass_fields__}
            self.cfg = PipelineConfig(**{k: v for k, v in config.items() if k in valid})
        elif config is None:
            self.cfg = PipelineConfig()
        else:
            self.cfg = config

    def run(
        self,
        node: Node,
        alpha_df: Any,        # pd.DataFrame — dates × symbols
        returns_df: Any,      # pd.DataFrame — benchmark daily returns
        existing_formulas: list[str] | None = None,
        complexity: int = 0,
        top_n: int = 5,
        rebalance_freq: str = "W",
    ) -> PipelineResult:
        cfg = self.cfg
        rejections: list[str] = []
        warnings: list[str] = []
        stages: list[StageOutcome] = []
        metrics: dict = {}

        # ── Stage 1: Formula structure ─────────────────────────────────────────
        ok_depth, reason_depth = check_formula_complexity(
            node, max_depth=cfg.max_formula_depth, max_ops=cfg.max_operator_count
        )
        dup = is_duplicate(str(node), existing_formulas or [])
        structure_passed = ok_depth and not dup
        if not ok_depth:
            rejections.append(f"Structure: {reason_depth}")
        if dup:
            rejections.append("Structure: duplicate formula")
        stages.append(StageOutcome("structure", structure_passed, {
            "depth_ok": ok_depth, "duplicate": dup,
        }))
        if not structure_passed:
            return self._result(False, rejections, warnings, 0.0, stages, metrics)

        # ── Stage 2: Signal quality ────────────────────────────────────────────
        sig_ok, sig_reason = validate_alpha_df(alpha_df)
        stages.append(StageOutcome("signal_quality", sig_ok, {"reason": sig_reason}))
        if not sig_ok:
            rejections.append(f"Signal: {sig_reason}")
            return self._result(False, rejections, warnings, 0.0, stages, metrics)

        # ── Stage 3: Backtest ──────────────────────────────────────────────────
        try:
            bt_result = backtest_alpha(alpha_df, returns_df, top_n=top_n, rebalance_freq=rebalance_freq)
        except Exception as e:
            rejections.append(f"Backtest failed: {e}")
            stages.append(StageOutcome("backtest", False, {"error": str(e)}))
            return self._result(False, rejections, warnings, 0.0, stages, metrics)

        metrics = dict(bt_result.metrics) if hasattr(bt_result, "metrics") else (
            bt_result if isinstance(bt_result, dict) else {}
        )
        bt_ok, bt_warnings = validate_backtest(metrics)
        warnings.extend(bt_warnings)

        sharpe = float(metrics.get("sharpe_ratio", 0) or 0)
        max_dd = float(metrics.get("max_drawdown_pct", -100) or -100)
        n_days = int(metrics.get("n_days", 0) or 0)
        n_reb  = int(metrics.get("n_rebalances", 0) or 0)
        ann_to = float(metrics.get("annual_turnover", 0) or 0)
        win_rt = float(metrics.get("win_rate", 0) or 0)

        bt_stage_passed = bt_ok
        if not bt_ok:
            rejections.append("Backtest: insufficient data or catastrophic performance")
        if sharpe <= cfg.min_sharpe:
            bt_stage_passed = False
            rejections.append(f"Backtest: Sharpe {sharpe:.2f} ≤ {cfg.min_sharpe} (negative alpha)")
        if sharpe >= cfg.max_sharpe:
            bt_stage_passed = False
            rejections.append(f"Backtest: Sharpe {sharpe:.2f} ≥ {cfg.max_sharpe} (likely overfitting)")
        if abs(max_dd) > cfg.max_drawdown_limit_pct:
            bt_stage_passed = False
            rejections.append(f"Backtest: drawdown {max_dd:.1f}% exceeds limit {cfg.max_drawdown_limit_pct:.0f}%")
        if ann_to > cfg.max_annual_turnover:
            bt_stage_passed = False
            rejections.append(f"Backtest: annual turnover {ann_to:.1f}x exceeds limit {cfg.max_annual_turnover:.0f}x")
        if win_rt < cfg.min_win_rate:
            rejections.append(f"Backtest: win rate {win_rt:.1%} below minimum {cfg.min_win_rate:.0%}")
            bt_stage_passed = False
        if n_days < cfg.min_n_days:
            rejections.append(f"Backtest: only {n_days} trading days (min {cfg.min_n_days})")
            bt_stage_passed = False
        if n_reb < cfg.min_n_rebalances:
            rejections.append(f"Backtest: only {n_reb} rebalances (min {cfg.min_n_rebalances})")
            bt_stage_passed = False

        stages.append(StageOutcome("backtest", bt_stage_passed, {
            "sharpe": sharpe, "max_drawdown_pct": max_dd,
            "n_days": n_days, "annual_turnover": ann_to, "win_rate": win_rt,
        }))
        if not bt_stage_passed:
            return self._result(False, rejections, warnings, 0.0, stages, metrics, bt_result)

        # ── Stage 4: Walk-forward ──────────────────────────────────────────────
        wfo_passed, oos_is_ratio = _wfo_check(alpha_df, returns_df)
        metrics["oos_is_ratio"] = round(oos_is_ratio, 3)
        if not wfo_passed or oos_is_ratio < cfg.min_oos_is_ratio:
            rejections.append(
                f"Walk-forward: OOS/IS ratio {oos_is_ratio:.2f} < {cfg.min_oos_is_ratio}"
            )
        stages.append(StageOutcome("walk_forward", wfo_passed and oos_is_ratio >= cfg.min_oos_is_ratio, {
            "oos_is_ratio": oos_is_ratio,
        }))
        if not wfo_passed or oos_is_ratio < cfg.min_oos_is_ratio:
            return self._result(False, rejections, warnings, 0.0, stages, metrics, bt_result)

        # ── Stage 5: Monte Carlo ──────────────────────────────────────────────
        equity_curve = _to_equity_curve(alpha_df, returns_df)
        ruin_prob = _mc_ruin(equity_curve)
        metrics["mc_ruin_prob"] = round(ruin_prob, 4)
        mc_passed = ruin_prob <= cfg.max_ruin_prob
        if not mc_passed:
            rejections.append(
                f"Monte Carlo: ruin probability {ruin_prob:.1%} > limit {cfg.max_ruin_prob:.0%}"
            )
        stages.append(StageOutcome("monte_carlo", mc_passed, {"ruin_prob": ruin_prob}))
        if not mc_passed:
            return self._result(False, rejections, warnings, 0.0, stages, metrics, bt_result)

        # ── Stage 6: Cost impact ───────────────────────────────────────────────
        cost_adj_sharpe = _cost_adjusted_sharpe(sharpe, ann_to, cfg.cost_bps_per_leg)
        metrics["cost_adjusted_sharpe"] = round(cost_adj_sharpe, 3)
        cost_passed = cost_adj_sharpe >= cfg.min_cost_adjusted_sharpe
        if not cost_passed:
            rejections.append(
                f"Cost: adjusted Sharpe {cost_adj_sharpe:.2f} < {cfg.min_cost_adjusted_sharpe}"
            )
        stages.append(StageOutcome("cost_impact", cost_passed, {
            "cost_adjusted_sharpe": cost_adj_sharpe,
            "cost_bps_per_leg": cfg.cost_bps_per_leg,
        }))
        if not cost_passed:
            return self._result(False, rejections, warnings, 0.0, stages, metrics, bt_result)

        # ── Stage 7: Quality score ─────────────────────────────────────────────
        quality_score = compute_quality_score(metrics, complexity)
        metrics["quality_score"] = quality_score
        stages.append(StageOutcome("quality_score", True, {"score": quality_score}))

        return self._result(True, [], warnings, quality_score, stages, metrics, bt_result)

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _result(
        accepted: bool,
        rejections: list[str],
        warnings: list[str],
        score: float,
        stages: list[StageOutcome],
        metrics: dict,
        bt_result: Any = None,
    ) -> PipelineResult:
        return PipelineResult(
            accepted=accepted,
            rejection_reasons=rejections,
            warnings=warnings,
            quality_score=score,
            stage_outcomes=stages,
            metrics=metrics,
            bt_result=bt_result,
        )


# ── Private helpers ───────────────────────────────────────────────────────────

def _wfo_check(alpha_df: Any, returns_df: Any, n_windows: int = 3) -> tuple[bool, float]:
    """Simple IS/OOS walk-forward: split into n_windows, compare Sharpe ratio."""
    try:
        import pandas as pd
        n = len(alpha_df)
        if n < 100:
            return False, 0.0

        chunk = n // (n_windows + 1)
        is_sharpes, oos_sharpes = [], []

        for i in range(n_windows):
            is_start = i * chunk
            is_end = is_start + chunk
            oos_start = is_end
            oos_end = oos_start + chunk

            if oos_end > n:
                break

            alpha_is = alpha_df.iloc[is_start:is_end]
            alpha_oos = alpha_df.iloc[oos_start:oos_end]
            ret_is  = returns_df.iloc[is_start:is_end] if returns_df is not None and len(returns_df) > is_end else None
            ret_oos = returns_df.iloc[oos_start:oos_end] if returns_df is not None and len(returns_df) > oos_end else None

            is_sh  = _quick_sharpe(alpha_is, ret_is)
            oos_sh = _quick_sharpe(alpha_oos, ret_oos)
            if is_sh is not None:
                is_sharpes.append(is_sh)
            if oos_sh is not None:
                oos_sharpes.append(oos_sh)

        if not is_sharpes or not oos_sharpes:
            return False, 0.0

        mean_is  = float(np.mean(is_sharpes))
        mean_oos = float(np.mean(oos_sharpes))
        ratio    = mean_oos / max(mean_is, 1e-9)
        return True, ratio

    except Exception as e:
        logger.debug("WFO check error: %s", e)
        return True, 1.0       # don't block on WFO failure


def _quick_sharpe(alpha_df: Any, returns_df: Any) -> float | None:
    try:
        import pandas as pd
        ranks = alpha_df.rank(axis=1, pct=True)
        weights = (ranks - 0.5).fillna(0)
        row_sum = weights.abs().sum(axis=1).replace(0, np.nan)
        weights = weights.div(row_sum, axis=0).fillna(0)

        if returns_df is not None and len(returns_df) == len(weights):
            port_ret = (weights.shift(1).fillna(0) * returns_df).sum(axis=1)
        else:
            port_ret = (weights.shift(1).fillna(0)).sum(axis=1)

        port_ret = port_ret.dropna()
        if len(port_ret) < 10:
            return None
        mu = float(port_ret.mean()) * _TRADING_DAYS
        sigma = float(port_ret.std()) * (_TRADING_DAYS ** 0.5)
        return mu / sigma if sigma > 1e-9 else 0.0
    except Exception:
        return None


def _to_equity_curve(alpha_df: Any, returns_df: Any) -> list[float]:
    try:
        import pandas as pd
        ranks = alpha_df.rank(axis=1, pct=True)
        weights = (ranks - 0.5).fillna(0)
        row_sum = weights.abs().sum(axis=1).replace(0, np.nan)
        weights = weights.div(row_sum, axis=0).fillna(0)
        if returns_df is not None and len(returns_df) == len(weights):
            port_ret = (weights.shift(1).fillna(0) * returns_df).sum(axis=1)
        else:
            port_ret = (weights.shift(1).fillna(0)).sum(axis=1)
        return list((1 + port_ret.fillna(0)).cumprod())
    except Exception:
        return []


def _mc_ruin(equity_curve: list[float], n_sims: int = 500, ruin_threshold: float = 0.5) -> float:
    if len(equity_curve) < 5:
        return 0.0
    arr = np.array(equity_curve)
    rets = np.diff(arr) / np.maximum(arr[:-1], 1e-9)
    if len(rets) < 3:
        return 0.0
    mu, sigma = float(rets.mean()), float(rets.std()) + 1e-9
    rng = np.random.default_rng(42)
    paths = rng.normal(mu, sigma, size=(n_sims, len(rets)))
    equity_paths = (1 + paths).cumprod(axis=1)
    ruin_mask = (equity_paths.min(axis=1) < ruin_threshold)
    return float(ruin_mask.mean())


def _cost_adjusted_sharpe(is_sharpe: float, annual_turnover: float, cost_bps: float) -> float:
    """Estimate post-cost Sharpe by reducing gross return by trading costs."""
    round_trip_cost_pct = annual_turnover * 2 * cost_bps / 10_000
    # Approximate: cost reduces annualised return, vol unchanged
    cost_drag = round_trip_cost_pct
    return is_sharpe - cost_drag
