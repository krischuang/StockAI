"""Reproducibility of validation gates and after-cost metrics (P2 audit fixes).

Identical inputs must produce identical Monte Carlo ruin probabilities,
factor ranking scores, walk-forward cluster warnings, and after-cost Sharpe —
across repeated reruns, with no dependence on wall-clock time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.analytics.after_cost_performance import (
    NormalizedTrade,
    SOURCE_INTERNAL_PAPER,
    _build_result,
)
from quant_platform.execution.costs import CostConfig
from quant_platform.factor_discovery.engine import _monte_carlo_ruin, compute_ranking_score
from quant_platform.research.walk_forward_cluster import (
    RegimePeriodResult,
    WalkForwardClusterValidator,
    _mc_ruin_fast,
)


def _equity_curve(drift: float = 0.0015, vol: float = 0.02, n: int = 250) -> list[float]:
    """Synthetic equity curve whose bootstrap ruin probability sits near the
    0.15/0.20 decision thresholds, so warning stability is actually exercised."""
    rng = np.random.default_rng(7)
    rets = rng.normal(drift, vol, n)
    return list(100.0 * np.cumprod(1 + rets))


# ── Monte Carlo ruin determinism ─────────────────────────────────────────────

class TestMonteCarloRuinDeterminism:
    def test_engine_ruin_identical_across_reruns(self):
        curve = _equity_curve()
        p1 = _monte_carlo_ruin(curve)
        p2 = _monte_carlo_ruin(curve)
        assert p1 == p2
        assert 0.0 < p1 < 1.0  # non-degenerate — determinism is doing real work

    def test_cluster_ruin_identical_across_reruns(self):
        curve = _equity_curve()
        q1 = _mc_ruin_fast(curve)
        q2 = _mc_ruin_fast(curve)
        assert q1 == q2
        assert 0.0 < q1 < 1.0

    def test_high_ruin_warning_condition_stable(self):
        # Same >0.20 condition used in AlphaEngine for "High ruin probability".
        curve = _equity_curve()
        flags = [_monte_carlo_ruin(curve) > 0.20 for _ in range(3)]
        assert len(set(flags)) == 1


# ── Factor ranking stability ─────────────────────────────────────────────────

class TestFactorRankingStability:
    def test_ranking_score_stable_across_reruns(self):
        curve = _equity_curve()
        metrics = {
            "sharpe_ratio": 1.4, "sortino_ratio": 1.9, "max_drawdown_pct": -18.0,
            "cagr": 0.22, "stability_score": 0.7,
        }
        oos_metrics = {"sharpe_ratio": 1.1}
        scores = [
            compute_ranking_score(metrics, oos_metrics, True, _monte_carlo_ruin(curve))
            for _ in range(3)
        ]
        assert len(set(scores)) == 1


# ── Walk-forward cluster warning stability ───────────────────────────────────

class TestWalkForwardClusterWarningStability:
    @staticmethod
    def _period_results(curve: list[float]) -> list[RegimePeriodResult]:
        # Two regime periods sharing the same equity curve; mc_ruin_prob is
        # recomputed on every call — the only potentially unstable input.
        return [
            RegimePeriodResult(
                label=label, regime_type=rtype, start="2020-01-01", end="2020-12-31",
                sharpe=sharpe, cagr=0.10, max_drawdown_pct=-15.0, win_rate=0.55,
                n_days=250, is_sharpe=1.0, oos_sharpe=0.8, sharpe_degradation=0.8,
                mc_ruin_prob=_mc_ruin_fast(curve), profitable=True,
            )
            for label, rtype, sharpe in [
                ("bull_2020", "bull", 1.2),
                ("bear_2020", "bear", 0.6),
            ]
        ]

    def test_rejection_reasons_stable_across_reruns(self):
        curve = _equity_curve()  # mean ruin > 0.15 → Monte Carlo rejection fires
        validator = WalkForwardClusterValidator()
        r1 = validator._aggregate(self._period_results(curve))
        r2 = validator._aggregate(self._period_results(curve))
        assert r1.rejection_reasons == r2.rejection_reasons
        assert any("ruin" in reason.lower() for reason in r1.rejection_reasons)
        assert r1.passed == r2.passed
        assert r1.robustness_score == r2.robustness_score


# ── After-cost Sharpe with unparseable exit dates ────────────────────────────

class TestAfterCostFallbackDates:
    def test_after_cost_sharpe_stable_when_exit_dates_unparseable(self):
        trades = [
            NormalizedTrade("AAPL", 10, 100.0, exit_price, "garbage", "not-a-date")
            for exit_price in (104.0, 97.0, 108.0, 99.0, 111.0, 95.0)
        ]
        cfg = CostConfig()
        r1 = _build_result("sid", SOURCE_INTERNAL_PAPER, list(trades), None, None, [], cfg, 100_000.0)
        r2 = _build_result("sid", SOURCE_INTERNAL_PAPER, list(trades), None, None, [], cfg, 100_000.0)
        assert np.isfinite(r1.after_cost_sharpe)
        assert r1.after_cost_sharpe == r2.after_cost_sharpe
        assert r1.after_cost_sortino == r2.after_cost_sortino
        assert r1.after_cost_max_drawdown == r2.after_cost_max_drawdown
