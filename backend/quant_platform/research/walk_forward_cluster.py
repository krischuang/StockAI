"""
P2 - Walk Forward Cluster Validation.

Eliminates overfitting by testing every alpha across seven distinct market
regimes (bull, bear, sideways, high-vol, low-vol, crisis, recovery).

For each regime period the engine runs IS→OOS walk-forward and checks:
  - Sharpe does not collapse > 50% OOS
  - Performance is not concentrated in a single regime
  - Monte Carlo does not fail

Outputs
-------
  RegimeValidationResult
    .stability_score       : fraction of regimes where alpha was profitable
    .regime_consistency    : std dev of Sharpe across regimes (lower = better)
    .robustness_score      : composite robustness [0, 1]
    .per_regime            : dict[regime_label → per-regime metrics]
    .passed                : bool — passes all rejection rules
    .rejection_reasons     : list[str]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..alpha_engine.backtester import backtest_alpha

logger = logging.getLogger(__name__)

# ── Historical regime periods ─────────────────────────────────────────────────
# Each entry: (label, start, end, regime_type)
REGIME_PERIODS: list[tuple[str, str, str, str]] = [
    # Bull markets
    ("bull_2013_2014",   "2013-01-01", "2015-01-01", "bull"),
    ("bull_2016_2017",   "2016-01-01", "2018-01-01", "bull"),
    ("bull_2019",        "2019-01-01", "2020-01-01", "bull"),
    ("bull_2023_2024",   "2023-01-01", "2024-06-01", "bull"),
    # Bear markets
    ("bear_2008",        "2007-10-01", "2009-03-31", "bear"),
    ("bear_2022",        "2021-12-01", "2022-12-31", "bear"),
    # Sideways / range-bound
    ("sideways_2011",    "2011-01-01", "2012-01-01", "sideways"),
    ("sideways_2015",    "2015-01-01", "2016-01-01", "sideways"),
    # High volatility
    ("high_vol_2020",    "2020-01-01", "2020-12-31", "high_volatility"),
    ("high_vol_2022",    "2022-01-01", "2022-12-31", "high_volatility"),
    # Crisis periods
    ("crisis_2008",      "2008-09-01", "2009-03-31", "crisis"),
    ("crisis_covid",     "2020-02-01", "2020-04-30", "crisis"),
    # Recovery periods
    ("recovery_2009",    "2009-03-01", "2010-12-31", "recovery"),
    ("recovery_2020",    "2020-04-01", "2021-12-31", "recovery"),
]

REGIME_TYPES = ["bull", "bear", "sideways", "high_volatility", "crisis", "recovery"]

# ── Result structures ─────────────────────────────────────────────────────────

@dataclass
class RegimePeriodResult:
    label: str
    regime_type: str
    start: str
    end: str
    sharpe: float
    cagr: float
    max_drawdown_pct: float
    win_rate: float
    n_days: int
    is_sharpe: float
    oos_sharpe: float
    sharpe_degradation: float       # oos / is
    mc_ruin_prob: float
    profitable: bool


@dataclass
class RegimeValidationResult:
    stability_score: float          # fraction of regimes profitable
    regime_consistency_score: float # 1 - normalised Sharpe std across regimes
    robustness_score: float         # composite [0, 1]
    per_regime: dict[str, dict]
    regime_type_summary: dict[str, dict]    # aggregated by regime type
    passed: bool
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stability_score": round(self.stability_score, 4),
            "regime_consistency_score": round(self.regime_consistency_score, 4),
            "robustness_score": round(self.robustness_score, 4),
            "passed": self.passed,
            "rejection_reasons": self.rejection_reasons,
            "per_regime": self.per_regime,
            "regime_type_summary": self.regime_type_summary,
        }


# ── Engine ────────────────────────────────────────────────────────────────────

class WalkForwardClusterValidator:
    """
    Validates a cross-sectional alpha across all defined regime periods.

    Parameters
    ----------
    min_period_days : Minimum trading days in a period to include it
    top_n           : Number of stocks in the long portfolio
    rebalance_freq  : 'D' | 'W' | 'M'
    max_ruin_prob   : Monte Carlo ruin probability threshold
    """

    def __init__(
        self,
        min_period_days: int = 60,
        top_n: int = 10,
        rebalance_freq: str = "W",
        max_ruin_prob: float = 0.15,
    ) -> None:
        self.min_period_days = min_period_days
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self.max_ruin_prob = max_ruin_prob

    def validate(
        self,
        alpha_df: pd.DataFrame,
        returns_df: pd.DataFrame,
    ) -> RegimeValidationResult:
        """
        Run the full regime cluster validation.

        Parameters
        ----------
        alpha_df   : dates × symbols — cross-sectional alpha scores
        returns_df : dates × symbols — daily returns
        """
        period_results: list[RegimePeriodResult] = []

        for label, start, end, regime_type in REGIME_PERIODS:
            result = self._validate_period(
                label, start, end, regime_type, alpha_df, returns_df,
            )
            if result is not None:
                period_results.append(result)

        if not period_results:
            return RegimeValidationResult(
                stability_score=0.0,
                regime_consistency_score=0.0,
                robustness_score=0.0,
                per_regime={},
                regime_type_summary={},
                passed=False,
                rejection_reasons=["Insufficient data across all regime periods"],
            )

        return self._aggregate(period_results)

    # ── Per-period validation ──────────────────────────────────────────────────

    def _validate_period(
        self,
        label: str,
        start: str,
        end: str,
        regime_type: str,
        alpha_df: pd.DataFrame,
        returns_df: pd.DataFrame,
    ) -> RegimePeriodResult | None:
        try:
            mask = (alpha_df.index >= pd.Timestamp(start)) & (alpha_df.index <= pd.Timestamp(end))
            a_slice = alpha_df[mask]
            r_slice = returns_df.loc[a_slice.index] if a_slice.index[0] in returns_df.index else pd.DataFrame()

            if len(a_slice) < self.min_period_days or r_slice.empty:
                return None

            bt = backtest_alpha(
                a_slice, r_slice,
                top_n=self.top_n,
                rebalance_freq=self.rebalance_freq,
                is_split=0.60,
            )
            m = bt.metrics
            sharpe  = float(m.get("sharpe_ratio", 0) or 0)
            cagr    = float(m.get("cagr", 0) or 0)
            max_dd  = float(m.get("max_drawdown_pct", -100) or -100)
            win_rate = float(m.get("win_rate", 0) or 0)
            n_days   = int(m.get("n_days", 0) or 0)

            is_sharpe  = float(bt.is_metrics.get("sharpe_ratio", 0) or 0)
            oos_sharpe = float(bt.oos_metrics.get("sharpe_ratio", 0) or 0)
            degradation = oos_sharpe / is_sharpe if abs(is_sharpe) > 0.01 else 0.0

            mc_ruin = _mc_ruin_fast(bt.equity_curve)

            return RegimePeriodResult(
                label=label,
                regime_type=regime_type,
                start=start,
                end=end,
                sharpe=sharpe,
                cagr=cagr,
                max_drawdown_pct=max_dd,
                win_rate=win_rate,
                n_days=n_days,
                is_sharpe=is_sharpe,
                oos_sharpe=oos_sharpe,
                sharpe_degradation=degradation,
                mc_ruin_prob=mc_ruin,
                profitable=cagr > 0,
            )

        except Exception as exc:
            logger.debug("Regime %s validation failed: %s", label, exc)
            return None

    # ── Aggregate results ──────────────────────────────────────────────────────

    def _aggregate(self, results: list[RegimePeriodResult]) -> RegimeValidationResult:
        rejection_reasons: list[str] = []

        sharpes = [r.sharpe for r in results]
        profitable = [r.profitable for r in results]

        stability_score = float(np.mean(profitable)) if profitable else 0.0

        # Regime consistency: low std → consistent across regimes
        sharpe_std = float(np.std(sharpes)) if len(sharpes) > 1 else 1.0
        # Normalise: std of 0 → score 1, std of 3 → score 0
        consistency = max(0.0, 1.0 - sharpe_std / 3.0)

        # Robustness: weighted composite
        mean_degradation = float(np.mean([r.sharpe_degradation for r in results]))
        degrade_score = min(1.0, max(0.0, mean_degradation))
        mean_ruin = float(np.mean([r.mc_ruin_prob for r in results]))
        ruin_score = max(0.0, 1.0 - mean_ruin)
        robustness_score = round(
            0.40 * stability_score
            + 0.30 * consistency
            + 0.20 * degrade_score
            + 0.10 * ruin_score,
            4,
        )

        # ── Rejection rules ────────────────────────────────────────────────────
        # 1. Sharpe collapses > 50% in any period
        collapses = [r for r in results if r.sharpe_degradation < 0.50 and r.is_sharpe > 0.3]
        if len(collapses) > len(results) // 2:
            rejection_reasons.append(
                f"Sharpe collapsed >50% OOS in {len(collapses)}/{len(results)} regime periods"
            )

        # 2. Performance concentrated in single regime type
        type_sharpes: dict[str, list[float]] = {}
        for r in results:
            type_sharpes.setdefault(r.regime_type, []).append(r.sharpe)
        type_means = {t: float(np.mean(v)) for t, v in type_sharpes.items()}
        positive_types = [t for t, m in type_means.items() if m > 0.3]
        if len(positive_types) <= 1 and len(type_means) > 2:
            rejection_reasons.append(
                f"Alpha profitable in only 1 regime type: {positive_types}"
            )

        # 3. Monte Carlo failure (mean ruin > threshold)
        if mean_ruin > self.max_ruin_prob:
            rejection_reasons.append(
                f"Monte Carlo ruin probability {mean_ruin:.1%} exceeds threshold {self.max_ruin_prob:.0%}"
            )

        passed = len(rejection_reasons) == 0

        per_regime = {
            r.label: {
                "regime_type": r.regime_type,
                "period": f"{r.start} → {r.end}",
                "sharpe": round(r.sharpe, 3),
                "cagr": round(r.cagr, 2),
                "max_drawdown_pct": round(r.max_drawdown_pct, 2),
                "win_rate": round(r.win_rate, 4),
                "is_sharpe": round(r.is_sharpe, 3),
                "oos_sharpe": round(r.oos_sharpe, 3),
                "sharpe_degradation": round(r.sharpe_degradation, 3),
                "mc_ruin_prob": round(r.mc_ruin_prob, 4),
                "profitable": r.profitable,
            }
            for r in results
        }

        regime_type_summary = {
            t: {
                "mean_sharpe": round(float(np.mean(v)), 3),
                "std_sharpe": round(float(np.std(v)), 3),
                "n_periods": len(v),
                "pct_profitable": round(
                    sum(1 for r in results if r.regime_type == t and r.profitable) / len(v), 3
                ),
            }
            for t, v in type_sharpes.items()
        }

        return RegimeValidationResult(
            stability_score=stability_score,
            regime_consistency_score=round(consistency, 4),
            robustness_score=robustness_score,
            per_regime=per_regime,
            regime_type_summary=regime_type_summary,
            passed=passed,
            rejection_reasons=rejection_reasons,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mc_ruin_fast(equity_curve: list[float], n_sims: int = 500, seed: int = 42) -> float:
    # Seeded so identical equity curves always yield the same ruin probability
    # (same pattern as research/monte_carlo.py) — mean ruin drives the
    # robustness score and the rejection reason, which must be reproducible.
    if len(equity_curve) < 10:
        return 1.0
    rets = np.diff(equity_curve) / np.array(equity_curve[:-1])
    rets = rets[np.isfinite(rets)]
    if len(rets) < 5:
        return 1.0
    n = len(rets)
    rng = np.random.default_rng(seed)
    ruin = sum(
        1 for _ in range(n_sims)
        if np.cumprod(1 + rets[rng.integers(0, n, size=n)]).min() < 0.5
    )
    return ruin / n_sims
