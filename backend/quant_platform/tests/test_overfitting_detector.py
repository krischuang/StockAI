"""Tests for the strategy similarity / overfitting detector (Phase 4.9)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.validation.overfitting import (
    RISK_EXTREME,
    RISK_HIGH,
    RISK_LOW,
    compute_family_key,
    compute_param_distance,
    evaluate_overfitting_risk,
)


def _candidate(cid: str, period: int, sharpe: float, *, template: str = "rsi_reversion",
               universe: str = "NASDAQ20", status: str | None = None) -> dict:
    return {
        "id": cid, "template": template, "universe": universe,
        "factors": ["RSI"],
        "rules": {"entry": [f"RSI_{period} < 30"], "exit": [f"RSI_{period} > 60"]},
        "params": {"rsi_period": period, "entry_rsi": 30, "exit_rsi": 60},
        "sharpe": sharpe,
        "status": status or ("PASSED_BACKTEST" if sharpe > 1.0 else "FAILED_FILTER"),
    }


class TestFamilyKeyAndDistance:
    def test_exact_duplicates_have_zero_param_distance(self):
        a = _candidate("a", 14, 0.9)
        b = _candidate("b", 14, 0.9)
        assert compute_family_key(a) == compute_family_key(b)
        assert compute_param_distance(a["params"], b["params"]) == 0.0

    def test_near_duplicates_share_family_key_ignoring_period_value(self):
        rsi14 = _candidate("a", 14, 0.9)
        rsi15 = _candidate("b", 15, 0.9)
        rsi16 = _candidate("c", 16, 0.9)
        assert compute_family_key(rsi14) == compute_family_key(rsi15) == compute_family_key(rsi16)

    def test_different_template_is_a_different_family(self):
        rsi = _candidate("a", 14, 0.9, template="rsi_reversion")
        sma = {**_candidate("b", 14, 0.9), "template": "sma_crossover",
               "rules": {"entry": ["SMA_10 crossabove SMA_50"], "exit": ["SMA_10 crossbelow SMA_50"]},
               "factors": ["MOVING_AVERAGE"]}
        assert compute_family_key(rsi) != compute_family_key(sma)

    def test_param_distance_increases_with_numeric_gap(self):
        close = compute_param_distance({"rsi_period": 14}, {"rsi_period": 15})
        far = compute_param_distance({"rsi_period": 14}, {"rsi_period": 50})
        assert 0.0 < close < far <= 1.0


class TestClusteringAndOvercrowding:
    def test_near_duplicates_are_clustered_into_the_same_family(self):
        pop = [_candidate(f"c{p}", p, 0.5) for p in (14, 15, 16, 17, 18)]
        result = evaluate_overfitting_risk(pop[0], pop)
        assert result.family_size == 5
        assert len(result.nearest_neighbor_ids) > 0

    def test_lonely_strategy_with_no_family_scores_low_risk(self):
        solo = _candidate("solo", 14, 1.0)
        result = evaluate_overfitting_risk(solo, [solo])
        assert result.family_size == 1
        assert result.overfitting_risk_level == RISK_LOW
        assert result.false_discovery_risk_score == 0.0


class TestNarrowParameterOverfitting:
    def test_narrow_parameter_success_increases_overfitting_risk(self):
        # RSI_16 is a spike (sharpe 2.5) surrounded by mediocre neighbours -> narrow peak
        pop = [
            _candidate("c14", 14, 0.4), _candidate("c15", 15, 0.3),
            _candidate("c16", 16, 2.5), _candidate("c17", 17, 0.3), _candidate("c18", 18, 0.2),
        ]
        outlier = evaluate_overfitting_risk(pop[2], pop)
        robust = evaluate_overfitting_risk(pop[0], pop)
        assert outlier.parameter_sensitivity_score > robust.parameter_sensitivity_score
        assert outlier.false_discovery_risk_score > robust.false_discovery_risk_score

    def test_robust_strategy_with_similar_performing_neighbours_scores_lower(self):
        pop = [_candidate(f"c{p}", p, 1.1 + 0.02 * i) for i, p in enumerate((14, 15, 16))]
        result = evaluate_overfitting_risk(pop[1], pop)
        assert result.overfitting_risk_level in (RISK_LOW, "MEDIUM")

    def test_lone_survivor_of_large_crowd_is_flagged(self):
        pop = [_candidate(f"c{p}", p, 0.3) for p in range(14, 20)]  # 6 near-duplicates, all fail
        pop[0] = _candidate("c14", 14, 3.0)  # only this one passes
        result = evaluate_overfitting_risk(pop[0], pop)
        assert result.lone_survivor_of_crowd is True
        assert result.overfitting_risk_level in (RISK_HIGH, RISK_EXTREME)


class TestHighRiskBlocksProfitabilityValidation:
    def test_extreme_overfitting_risk_level_is_a_valid_blocking_signal(self):
        """Sanity check that EXTREME/HIGH are exactly the levels the
        profitability_validation pipeline stage treats as blocking (see
        DEFAULT_PROFITABILITY_THRESHOLDS / _step_profitability_validation)."""
        pop = [_candidate(f"c{p}", p, 0.2) for p in range(14, 22)]
        pop[0] = _candidate("c14", 14, 5.0)
        result = evaluate_overfitting_risk(pop[0], pop)
        assert result.overfitting_risk_level in (RISK_HIGH, RISK_EXTREME)
        assert result.overfitting_risk_level in ("HIGH", "EXTREME")  # exact strings the orchestrator checks against
