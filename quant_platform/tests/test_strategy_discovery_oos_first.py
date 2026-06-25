"""Phase 4.6 — OOS-First Candidate Filtering tests.

Covers 8 scenarios:
  1. PASSED_FILTER  — all hard rules pass, no warnings
  2. PASSED_WITH_WARNINGS — hard rules pass, train Sharpe triggers warning
  3. FAILED_FILTER  — OOS Sharpe below threshold (primary hard gate)
  4. FAILED_FILTER  — multiple hard rules fail simultaneously
  5. Regime-sensitivity warning fires when OOS strong + train weak
  6. Optional hard gate: require_positive_full_period_sharpe=True
  7. Optional hard gate: require_positive_train_sharpe=True
  8. Classification precedence: hard failure wins over warnings
"""
from __future__ import annotations

import pytest

from quant_platform.strategy_discovery.definitions import DEFAULT_FILTER_CONFIG, PeriodResult
from quant_platform.strategy_discovery.filter_engine import FilterResult, apply_filters


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pr(
    period: str = "oos",
    sharpe: float = 1.5,
    total_return: float = 0.20,
    max_drawdown: float = 0.10,
    num_trades: int = 50,
    win_rate: float = 0.55,
    profit_factor: float = 1.5,
) -> PeriodResult:
    return PeriodResult(
        period=period,
        start="2025-01-01",
        end="2026-01-01",
        total_return=total_return,
        cagr=total_return,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        num_trades=num_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
    )


def _full(
    total_trades: int = 80,
    sharpe: float = 0.6,
    max_drawdown: float = 0.12,
    profit_factor: float = 1.4,
    total_return: float = 0.30,
) -> dict:
    return {
        "total_trades": total_trades,
        "sharpe":        sharpe,
        "max_drawdown":  max_drawdown,
        "profit_factor": profit_factor,
        "total_return":  total_return,
    }


def _apply(
    oos_sharpe:   float = 1.5,
    train_sharpe: float = 0.8,
    full_sharpe:  float = 0.6,
    oos_return:   float = 0.20,
    config: dict | None = None,
) -> FilterResult:
    period_results = {
        "train": _pr("train", sharpe=train_sharpe),
        "oos":   _pr("oos",   sharpe=oos_sharpe, total_return=oos_return),
    }
    full_m = _full(sharpe=full_sharpe)
    return apply_filters(
        full_metrics    = full_m,
        period_results  = period_results,
        n_stocks_tested = 5,
        recent_3m_return = 0.03,
        config          = config,
    )


# ── Scenario 1: PASSED_FILTER — clean pass, no warnings ──────────────────────

class TestScenario1_PassedFilter:
    def test_classification(self):
        res = _apply(oos_sharpe=1.5, train_sharpe=0.8, full_sharpe=0.6)
        assert res.classification == "PASSED_FILTER"

    def test_passed_true(self):
        res = _apply(oos_sharpe=1.5, train_sharpe=0.8, full_sharpe=0.6)
        assert res.passed is True

    def test_no_hard_failures(self):
        res = _apply(oos_sharpe=1.5, train_sharpe=0.8, full_sharpe=0.6)
        assert res.hard_failures == []

    def test_no_warnings(self):
        res = _apply(oos_sharpe=1.5, train_sharpe=0.8, full_sharpe=0.6)
        assert res.warnings == []

    def test_no_rejection_reasons(self):
        res = _apply(oos_sharpe=1.5, train_sharpe=0.8, full_sharpe=0.6)
        assert res.rejection_reasons == []


# ── Scenario 2: PASSED_WITH_WARNINGS — hard pass, soft warning ───────────────

class TestScenario2_PassedWithWarnings:
    """Config: full-period Sharpe warning threshold = 0.5.
    OOS passes (1.5 ≥ 0.8), full-period Sharpe 0.3 < 0.5 → warning.
    """
    def setup_method(self):
        self.cfg = {**DEFAULT_FILTER_CONFIG, "min_full_period_sharpe_warning": 0.5}
        self.res = _apply(oos_sharpe=1.5, full_sharpe=0.3, config=self.cfg)

    def test_classification(self):
        assert self.res.classification == "PASSED_WITH_WARNINGS"

    def test_passed_is_true(self):
        assert self.res.passed is True

    def test_no_hard_failures(self):
        assert self.res.hard_failures == []

    def test_has_warnings(self):
        assert len(self.res.warnings) > 0

    def test_primary_warning_reason(self):
        assert self.res.primary_warning_reason == "min_full_period_sharpe_warning"

    def test_warning_not_in_rejection_reasons(self):
        assert not any("full" in r.lower() for r in self.res.rejection_reasons)


# ── Scenario 3: FAILED_FILTER — OOS Sharpe below hard threshold ──────────────

class TestScenario3_OosSharpeFail:
    def setup_method(self):
        self.res = _apply(oos_sharpe=0.5)   # 0.5 < 0.8 threshold

    def test_classification(self):
        assert self.res.classification == "FAILED_FILTER"

    def test_passed_false(self):
        assert self.res.passed is False

    def test_primary_failure_is_oos_sharpe(self):
        assert self.res.primary_failure_reason == "min_oos_sharpe"

    def test_hard_failure_exists(self):
        names = [r.rule_name for r in self.res.hard_failures]
        assert "min_oos_sharpe" in names

    def test_rejection_message_mentions_oos(self):
        assert any("OOS" in r for r in self.res.rejection_reasons)


# ── Scenario 4: FAILED_FILTER — multiple hard rules fail ─────────────────────

class TestScenario4_MultipleHardFail:
    def setup_method(self):
        period_results = {
            "train": _pr("train", sharpe=0.8),
            "oos":   _pr("oos", sharpe=0.5, total_return=-0.05),
        }
        full_m = _full(total_trades=10, sharpe=0.1, max_drawdown=0.40)
        self.res = apply_filters(
            full_metrics    = full_m,
            period_results  = period_results,
            n_stocks_tested = 1,
            recent_3m_return = -0.20,
        )

    def test_failed(self):
        assert self.res.passed is False

    def test_multiple_failures(self):
        assert len(self.res.hard_failures) > 1

    def test_oos_sharpe_among_failures(self):
        names = [r.rule_name for r in self.res.hard_failures]
        assert "min_oos_sharpe" in names

    def test_all_failures_not_warnings(self):
        for f in self.res.hard_failures:
            assert f.is_warning is False


# ── Scenario 5: Regime-sensitivity warning ────────────────────────────────────

class TestScenario5_RegimeSensitivity:
    """OOS Sharpe strong (1.5 ≥ 0.8) but train Sharpe very weak (0.1 < 0.3)."""
    def setup_method(self):
        self.res = _apply(oos_sharpe=1.5, train_sharpe=0.1)

    def test_regime_sensitivity_property(self):
        assert self.res.regime_sensitivity_warning is True

    def test_regime_in_warning_rules(self):
        names = [r.rule_name for r in self.res.warnings]
        assert "regime_sensitivity" in names

    def test_still_passes_hard_rules(self):
        assert self.res.passed is True

    def test_classification_is_warning(self):
        assert self.res.classification == "PASSED_WITH_WARNINGS"

    def test_regime_is_soft_only(self):
        regime_rules = [r for r in self.res.filter_diagnostics if r.rule_name == "regime_sensitivity"]
        for r in regime_rules:
            assert r.is_warning is True


# ── Scenario 6: Optional gate — require_positive_full_period_sharpe=True ─────

class TestScenario6_RequirePositiveFullPeriodSharpe:
    def test_negative_full_sharpe_fails_when_required(self):
        cfg = {**DEFAULT_FILTER_CONFIG, "require_positive_full_period_sharpe": True}
        res = _apply(oos_sharpe=1.5, full_sharpe=-0.1, config=cfg)
        assert res.passed is False
        names = [r.rule_name for r in res.hard_failures]
        assert "require_positive_full_period_sharpe" in names

    def test_positive_full_sharpe_passes_when_required(self):
        cfg = {**DEFAULT_FILTER_CONFIG, "require_positive_full_period_sharpe": True}
        res = _apply(oos_sharpe=1.5, full_sharpe=0.5, config=cfg)
        # passes the require_positive gate
        fp_rules = [r for r in res.hard_failures if r.rule_name == "require_positive_full_period_sharpe"]
        assert fp_rules == []

    def test_negative_full_sharpe_is_only_warning_when_not_required(self):
        cfg = {**DEFAULT_FILTER_CONFIG, "require_positive_full_period_sharpe": False}
        res = _apply(oos_sharpe=1.5, full_sharpe=-0.5, config=cfg)
        # hard failures should not include the require gate
        names = [r.rule_name for r in res.hard_failures]
        assert "require_positive_full_period_sharpe" not in names


# ── Scenario 7: Optional gate — require_positive_train_sharpe=True ───────────

class TestScenario7_RequirePositiveTrainSharpe:
    def test_negative_train_sharpe_fails_when_required(self):
        cfg = {**DEFAULT_FILTER_CONFIG, "require_positive_train_sharpe": True}
        res = _apply(oos_sharpe=1.5, train_sharpe=-0.2, config=cfg)
        assert res.passed is False
        names = [r.rule_name for r in res.hard_failures]
        assert "require_positive_train_sharpe" in names

    def test_positive_train_sharpe_passes_when_required(self):
        cfg = {**DEFAULT_FILTER_CONFIG, "require_positive_train_sharpe": True}
        res = _apply(oos_sharpe=1.5, train_sharpe=0.3, config=cfg)
        ts_rules = [r for r in res.hard_failures if r.rule_name == "require_positive_train_sharpe"]
        assert ts_rules == []


# ── Scenario 8: Classification precedence — hard failure wins over warnings ───

class TestScenario8_HardFailureWinsOverWarnings:
    """Even if warning thresholds are triggered, a hard failure → FAILED_FILTER."""
    def setup_method(self):
        cfg = {
            **DEFAULT_FILTER_CONFIG,
            "min_full_period_sharpe_warning": 0.5,
            "min_train_sharpe_warning":       0.5,
        }
        # OOS Sharpe below hard threshold AND full/train warnings would fire
        self.res = _apply(
            oos_sharpe=0.5,    # hard fail
            train_sharpe=0.1,  # warning
            full_sharpe=0.1,   # warning
            config=cfg,
        )

    def test_classification_is_failed_not_warning(self):
        assert self.res.classification == "FAILED_FILTER"

    def test_hard_failure_present(self):
        names = [r.rule_name for r in self.res.hard_failures]
        assert "min_oos_sharpe" in names

    def test_passed_false(self):
        assert self.res.passed is False


# ── to_dict contract ──────────────────────────────────────────────────────────

class TestFilterResultToDict:
    def test_to_dict_has_classification(self):
        res = _apply(oos_sharpe=1.5)
        d = res.to_dict()
        assert "classification" in d
        assert d["classification"] in ("PASSED_FILTER", "PASSED_WITH_WARNINGS", "FAILED_FILTER")

    def test_to_dict_has_hard_failures_and_warnings(self):
        res = _apply(oos_sharpe=1.5)
        d = res.to_dict()
        # filter_diagnostics is the raw list; classification is the derived field
        assert "filter_diagnostics" in d
        assert "primary_failure_reason" in d
        assert "primary_warning_reason" in d
        assert "regime_sensitivity_warning" in d

    def test_rule_result_to_dict_has_is_warning(self):
        res = _apply(oos_sharpe=1.5)
        for r in res.filter_diagnostics:
            d = r.to_dict()
            assert "is_warning" in d
            assert isinstance(d["is_warning"], bool)
