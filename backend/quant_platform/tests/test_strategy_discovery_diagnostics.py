"""Tests for Strategy Discovery Filter Diagnostics.

Coverage:
  - candidate failing one rule
  - candidate failing multiple rules
  - rejection summary counts
  - closest-to-passing ranking
  - relaxed threshold preview (scenarios A–E)
  - no production threshold mutation
  - no candidate promotion from preview
"""
from __future__ import annotations

import json
import pytest

from quant_platform.strategy_discovery.definitions import (
    DEFAULT_FILTER_CONFIG,
    PeriodResult,
)
from quant_platform.strategy_discovery.filter_engine import (
    FilterRuleResult,
    apply_filters,
)
from quant_platform.strategy_discovery.filter_diagnostics import (
    compute_rejection_summary,
    compute_relaxed_preview,
    get_closest_to_passing,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _period(period: str, sharpe: float = 1.5, total_return: float = 0.15) -> PeriodResult:
    return PeriodResult(
        period=period,
        start="2020-01-01",
        end="2023-12-31",
        total_return=total_return,
        cagr=0.10,
        sharpe=sharpe,
        max_drawdown=-0.10,
        num_trades=50,
        win_rate=0.55,
        profit_factor=1.5,
    )


def _good_metrics(**overrides) -> dict:
    base = {
        "total_trades":   50,
        "max_drawdown":  -0.10,
        "sharpe":         1.5,
        "profit_factor":  1.5,
        "cagr":           0.20,
        "total_return":   0.40,
    }
    return {**base, **overrides}


def _good_periods(**overrides) -> dict[str, PeriodResult]:
    base = {
        "train":      _period("train",      sharpe=1.5),
        "validation": _period("validation", sharpe=1.3),
        "oos":        _period("oos",        sharpe=1.2, total_return=0.10),
    }
    return {**base, **overrides}


def _candidate(
    id: str,
    filter_passed: int = 0,
    sharpe: float = 0.5,
    profit_factor: float = 1.1,
    num_trades: int = 25,
    max_drawdown: float = -0.30,
    n_stocks_tested: int = 3,
    recent_3m_return: float = -0.05,
    oos_return: float = 0.05,
    oos_sharpe: float = 0.8,
    train_sharpe: float = 1.0,
    filter_failure_reasons: list | None = None,
) -> dict:
    oos_m   = {"total_return": oos_return, "sharpe": oos_sharpe, "start": "2025-01-01", "end": "2026-06-20"}
    train_m = {"total_return": 0.30, "sharpe": train_sharpe, "start": "2020-01-01", "end": "2023-12-31"}
    period_metrics = {
        "train":      {**train_m, "period": "train"},
        "validation": {"total_return": 0.10, "sharpe": 1.0, "start": "2024-01-01", "end": "2024-12-31", "period": "validation"},
        "oos":        {**oos_m, "period": "oos"},
    }
    full_metrics = {
        "total_trades":  num_trades,
        "max_drawdown":  max_drawdown,
        "sharpe":        sharpe,
        "profit_factor": profit_factor,
        "cagr":          sharpe * 0.10,
        "total_return":  sharpe * 0.20,
    }
    return {
        "id":                  id,
        "name":                f"Strategy-{id}",
        "universe":            "NASDAQ20",
        "filter_passed":       filter_passed,
        "sharpe":              sharpe,
        "profit_factor":       profit_factor,
        "num_trades":          num_trades,
        "max_drawdown":        max_drawdown,
        "n_stocks_tested":     n_stocks_tested,
        "recent_3m_return":    recent_3m_return,
        "ranking_score":       sharpe * 0.3,
        "oos_metrics":         json.dumps(oos_m),
        "train_metrics":       json.dumps(train_m),
        "period_metrics":      json.dumps(period_metrics),
        "full_metrics":        json.dumps(full_metrics),
        "filter_failure_reasons": json.dumps(filter_failure_reasons or []),
    }


# ── apply_filters tests ────────────────────────────────────────────────────────

class TestApplyFilters:
    def test_all_pass_produces_empty_rejections(self):
        res = apply_filters(
            full_metrics=_good_metrics(),
            period_results=_good_periods(),
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        assert res.passed is True
        assert res.rejection_reasons == []
        assert all(r.passed for r in res.filter_diagnostics)

    def test_single_rule_failure_min_oos_sharpe(self):
        # OOS Sharpe 0.5 < 0.8 default threshold → hard failure on min_oos_sharpe.
        # Use a very low train.sharpe (< 0.1) so the stability check is skipped and
        # min_oos_sharpe is the sole hard failure.
        periods = {
            "train": _period("train", sharpe=0.05),   # < 0.1 → stability check skipped
            "oos":   _period("oos",   sharpe=0.5, total_return=0.10),
        }
        res = apply_filters(
            full_metrics=_good_metrics(),
            period_results=periods,
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        assert res.passed is False
        hard_failures = [r for r in res.filter_diagnostics if not r.passed and not r.is_warning]
        assert len(hard_failures) == 1
        assert hard_failures[0].rule_name == "min_oos_sharpe"
        assert hard_failures[0].actual_value == pytest.approx(0.5, abs=1e-3)
        assert hard_failures[0].required_value == pytest.approx(0.8, abs=1e-3)
        assert hard_failures[0].margin_to_pass == pytest.approx(-0.3, abs=1e-3)
        assert hard_failures[0].severity in ("medium", "high", "critical")

    def test_multiple_rule_failures(self):
        # OOS Sharpe 0.3 (hard fail) + profit_factor 1.0 (hard fail) + trades 10 (hard fail)
        res = apply_filters(
            full_metrics=_good_metrics(profit_factor=1.0, total_trades=10),
            period_results=_good_periods(oos=_period("oos", sharpe=0.3, total_return=0.10)),
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        assert res.passed is False
        hard_names = {r.rule_name for r in res.filter_diagnostics if not r.passed and not r.is_warning}
        assert "min_oos_sharpe"    in hard_names
        assert "min_profit_factor" in hard_names
        assert "min_trades"        in hard_names

    def test_max_drawdown_margin_sign(self):
        # drawdown of 30% exceeds 25% limit → margin should be negative
        res = apply_filters(
            full_metrics=_good_metrics(max_drawdown=-0.30),
            period_results=_good_periods(),
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        dd_rule = next(r for r in res.filter_diagnostics if r.rule_name == "max_drawdown")
        assert not dd_rule.passed
        assert dd_rule.margin_to_pass < 0

    def test_oos_return_missing_produces_failure(self):
        periods = _good_periods()
        del periods["oos"]
        res = apply_filters(
            full_metrics=_good_metrics(),
            period_results=periods,
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        assert res.passed is False
        oos_rule = next(r for r in res.filter_diagnostics if r.rule_name == "oos_return")
        assert not oos_rule.passed
        assert oos_rule.actual_value is None

    def test_oos_sharpe_stability_configurable(self):
        periods = _good_periods(
            train=_period("train", sharpe=2.0),
            oos=_period("oos",   sharpe=0.6, total_return=0.05),
        )
        # ratio = 0.6/2.0 = 0.30 — fails default 0.5 but passes 0.3
        res_default = apply_filters(
            full_metrics=_good_metrics(),
            period_results=periods,
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        stability_default = next(
            r for r in res_default.filter_diagnostics if r.rule_name == "oos_sharpe_stability"
        )
        assert not stability_default.passed

        res_relaxed = apply_filters(
            full_metrics=_good_metrics(),
            period_results=periods,
            n_stocks_tested=5,
            recent_3m_return=0.05,
            config={"oos_sharpe_stability_ratio": 0.3},
        )
        stability_relaxed = next(
            r for r in res_relaxed.filter_diagnostics if r.rule_name == "oos_sharpe_stability"
        )
        assert stability_relaxed.passed

    def test_primary_failure_reason_most_critical(self):
        res = apply_filters(
            full_metrics=_good_metrics(profit_factor=0.9, total_trades=5),
            period_results=_good_periods(),
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        assert res.primary_failure_reason is not None
        assert res.primary_failure_reason in {"min_profit_factor", "min_trades"}

    def test_diagnostics_count_matches_rules(self):
        res = apply_filters(
            full_metrics=_good_metrics(),
            period_results=_good_periods(),
            n_stocks_tested=5,
            recent_3m_return=0.05,
        )
        # Hard rules: min_trades, max_drawdown, min_oos_sharpe, min_profit_factor,
        #   oos_return, min_stocks, recent_3m, oos_sharpe_stability (train.sharpe > 0.1)
        # Warning rules: min_full_period_sharpe_warning, min_train_sharpe_warning, regime_sensitivity
        # Total: 8 + 3 = 11
        assert len(res.filter_diagnostics) == 11

    def test_filter_rule_result_to_dict(self):
        r = FilterRuleResult(
            rule_name="min_sharpe",
            actual_value=0.42,
            required_value=1.0,
            margin_to_pass=-0.58,
            passed=False,
            severity="high",
        )
        d = r.to_dict()
        assert d["rule_name"] == "min_sharpe"
        assert d["actual_value"] == pytest.approx(0.42, abs=1e-3)
        assert d["required_value"] == pytest.approx(1.0, abs=1e-3)
        assert d["margin_to_pass"] == pytest.approx(-0.58, abs=1e-3)
        assert d["passed"] is False
        assert d["severity"] == "high"


# ── compute_rejection_summary tests ───────────────────────────────────────────

class TestRejectionSummary:
    def _make_candidates_with_diags(self) -> list[dict]:
        """3 failed candidates each with different failure patterns."""
        diags_oos_sharpe_only = [
            {"rule_name": "min_oos_sharpe", "actual_value": 0.5, "required_value": 0.8,
             "margin_to_pass": -0.3, "passed": False, "severity": "high", "is_warning": False},
            {"rule_name": "min_trades", "actual_value": 50.0, "required_value": 30.0,
             "margin_to_pass": 20.0, "passed": True, "severity": "low", "is_warning": False},
        ]
        diags_multi = [
            {"rule_name": "min_oos_sharpe", "actual_value": 0.3, "required_value": 0.8,
             "margin_to_pass": -0.5, "passed": False, "severity": "critical", "is_warning": False},
            {"rule_name": "min_profit_factor", "actual_value": 1.0, "required_value": 1.2,
             "margin_to_pass": -0.2, "passed": False, "severity": "medium", "is_warning": False},
            {"rule_name": "min_trades", "actual_value": 15.0, "required_value": 30.0,
             "margin_to_pass": -15.0, "passed": False, "severity": "critical", "is_warning": False},
        ]
        passed_diags = [
            {"rule_name": "min_oos_sharpe", "actual_value": 1.5, "required_value": 0.8,
             "margin_to_pass": 0.7, "passed": True, "severity": "low", "is_warning": False},
        ]
        return [
            {**_candidate("a"), "filter_failure_reasons": json.dumps(diags_oos_sharpe_only)},
            {**_candidate("b"), "filter_failure_reasons": json.dumps(diags_multi)},
            {**_candidate("c", filter_passed=1), "filter_failure_reasons": json.dumps(passed_diags)},
        ]

    def test_totals(self):
        candidates = self._make_candidates_with_diags()
        summary = compute_rejection_summary(candidates)
        assert summary["total_generated"] == 3
        assert summary["total_passed"] == 1
        assert summary["total_failed"] == 2

    def test_rule_counts(self):
        candidates = self._make_candidates_with_diags()
        summary = compute_rejection_summary(candidates)
        # min_oos_sharpe: both failed candidates failed it
        assert summary["failed_by_min_oos_sharpe"] == 2
        # min_profit_factor: only candidate b
        assert summary["failed_by_min_profit_factor"] == 1
        # min_trades: only candidate b
        assert summary["failed_by_min_trades"] == 1

    def test_avg_failed_rules(self):
        candidates = self._make_candidates_with_diags()
        summary = compute_rejection_summary(candidates)
        # a fails 1 rule, b fails 3 rules → avg = (1+3)/2 = 2.0
        assert summary["avg_failed_rules_per_candidate"] == pytest.approx(2.0, abs=0.01)

    def test_empty_candidates(self):
        summary = compute_rejection_summary([])
        assert summary["total_generated"] == 0
        assert summary["total_passed"] == 0
        assert summary["total_failed"] == 0
        assert summary["avg_failed_rules_per_candidate"] == 0.0

    def test_all_summary_keys_present(self):
        summary = compute_rejection_summary([])
        required_keys = {
            "failed_by_min_trades", "failed_by_max_drawdown", "failed_by_min_oos_sharpe",
            "failed_by_min_profit_factor", "failed_by_oos_return", "failed_by_multi_stock",
            "failed_by_recent_3m", "failed_by_oos_sharpe_stability",
            "total_generated", "total_passed", "total_failed",
            "avg_failed_rules_per_candidate",
        }
        assert required_keys.issubset(summary.keys())


# ── get_closest_to_passing tests ──────────────────────────────────────────────

class TestClosestToPassing:
    def _make_diag(self, rule: str, margin: float, passed: bool, severity: str = "high") -> dict:
        return {
            "rule_name":      rule,
            "actual_value":   1.0 + margin,
            "required_value": 1.0,
            "margin_to_pass": margin,
            "passed":         passed,
            "severity":       severity,
        }

    def test_order_by_failed_rule_count(self):
        # c1 fails 1 rule, c2 fails 2 rules → c1 should come first
        c1_diags = [
            self._make_diag("min_sharpe", -0.1, False),
            self._make_diag("min_trades", 10.0, True),
        ]
        c2_diags = [
            self._make_diag("min_sharpe",    -0.5, False),
            self._make_diag("min_profit_factor", -0.2, False),
        ]
        candidates = [
            {**_candidate("c2"), "filter_failure_reasons": json.dumps(c2_diags)},
            {**_candidate("c1"), "filter_failure_reasons": json.dumps(c1_diags)},
        ]
        result = get_closest_to_passing(candidates, n=10)
        assert result[0]["candidate_id"] == "c1"
        assert result[1]["candidate_id"] == "c2"

    def test_tiebreak_by_margin(self):
        # Both fail 1 rule; c_close has smaller deficit → should rank first
        c_close_diags  = [self._make_diag("min_sharpe", -0.05, False)]
        c_far_diags    = [self._make_diag("min_sharpe", -0.80, False)]
        candidates = [
            {**_candidate("far"),   "filter_failure_reasons": json.dumps(c_far_diags)},
            {**_candidate("close"), "filter_failure_reasons": json.dumps(c_close_diags)},
        ]
        result = get_closest_to_passing(candidates, n=10)
        assert result[0]["candidate_id"] == "close"

    def test_excludes_passed_candidates(self):
        c_passed = {**_candidate("passed", filter_passed=1), "filter_failure_reasons": "[]"}
        c_failed = {**_candidate("failed"), "filter_failure_reasons": json.dumps(
            [self._make_diag("min_sharpe", -0.1, False)]
        )}
        result = get_closest_to_passing([c_passed, c_failed], n=10)
        ids = [r["candidate_id"] for r in result]
        assert "passed" not in ids
        assert "failed" in ids

    def test_result_fields(self):
        c = {**_candidate("x"), "filter_failure_reasons": json.dumps(
            [self._make_diag("min_sharpe", -0.2, False, severity="high")]
        )}
        result = get_closest_to_passing([c], n=10)
        assert len(result) == 1
        entry = result[0]
        required_keys = {
            "candidate_id", "strategy_name", "universe", "score",
            "failed_rule_count", "primary_failure_reason", "margin_to_pass",
            "sharpe", "profit_factor", "trade_count", "max_drawdown",
            "oos_return", "oos_sharpe", "train_sharpe",
        }
        assert required_keys.issubset(entry.keys())

    def test_respects_n_limit(self):
        candidates = [
            {**_candidate(str(i)), "filter_failure_reasons": json.dumps(
                [self._make_diag("min_sharpe", -float(i), False)]
            )}
            for i in range(1, 20)
        ]
        result = get_closest_to_passing(candidates, n=5)
        assert len(result) == 5

    def test_primary_failure_reason_populated(self):
        c = {**_candidate("y"), "filter_failure_reasons": json.dumps([
            self._make_diag("min_sharpe",        -0.6, False, "critical"),
            self._make_diag("min_profit_factor", -0.1, False, "medium"),
        ])}
        result = get_closest_to_passing([c], n=10)
        # Critical rule should be the primary failure
        assert result[0]["primary_failure_reason"] == "min_sharpe"


# ── compute_relaxed_preview tests ─────────────────────────────────────────────

class TestRelaxedPreview:
    def _make_borderline_candidate(self, id: str, sharpe: float) -> dict:
        """Candidate that fails only min_sharpe by a controllable amount."""
        diags = [{
            "rule_name": "min_sharpe", "actual_value": sharpe,
            "required_value": 1.0, "margin_to_pass": sharpe - 1.0,
            "passed": False, "severity": "high",
        }]
        pm = {
            "train":      {"total_return": 0.3, "sharpe": 1.5, "start": "2020-01-01", "end": "2023-12-31", "period": "train"},
            "validation": {"total_return": 0.1, "sharpe": 1.0, "start": "2024-01-01", "end": "2024-12-31", "period": "validation"},
            "oos":        {"total_return": 0.05, "sharpe": 0.8, "start": "2025-01-01", "end": "2026-06-20", "period": "oos"},
        }
        fm = {
            "total_trades": 50, "max_drawdown": -0.10,
            "sharpe": sharpe, "profit_factor": 1.5,
            "cagr": 0.15, "total_return": 0.30,
        }
        return {
            **_candidate(id, sharpe=sharpe),
            "filter_failure_reasons": json.dumps(diags),
            "period_metrics": json.dumps(pm),
            "full_metrics": json.dumps(fm),
        }

    def test_scenario_A_increases_pass_count(self):
        # sharpe=0.8 fails default (1.0) but passes scenario A (0.7)
        c = self._make_borderline_candidate("a", sharpe=0.75)
        results = compute_relaxed_preview([c])
        assert results["A"]["would_pass_count"] >= 1
        assert "a" in results["A"]["newly_passing_candidate_ids"]

    def test_scenario_D_min_trades(self):
        # Candidate that fails only min_trades (25 < 30) should pass scenario D (min=20)
        pm = {
            "train":      {"total_return": 0.3, "sharpe": 1.5, "start": "2020-01-01", "end": "2023-12-31", "period": "train"},
            "validation": {"total_return": 0.1, "sharpe": 1.0, "start": "2024-01-01", "end": "2024-12-31", "period": "validation"},
            "oos":        {"total_return": 0.05, "sharpe": 0.9, "start": "2025-01-01", "end": "2026-06-20", "period": "oos"},
        }
        fm = {
            "total_trades": 25, "max_drawdown": -0.10,
            "sharpe": 1.5, "profit_factor": 1.5,
            "cagr": 0.20, "total_return": 0.40,
        }
        c = {
            **_candidate("d_cand", num_trades=25, sharpe=1.5, profit_factor=1.5),
            "period_metrics": json.dumps(pm),
            "full_metrics": json.dumps(fm),
        }
        results = compute_relaxed_preview([c])
        assert results["D"]["would_pass_count"] >= 1

    def test_all_scenarios_present(self):
        results = compute_relaxed_preview([])
        assert set(results.keys()) == {"A", "B", "C", "D", "E"}

    def test_scenario_result_fields(self):
        results = compute_relaxed_preview([])
        for scenario in ("A", "B", "C", "D", "E"):
            r = results[scenario]
            assert "scenario"                      in r
            assert "config_changes"                in r
            assert "would_pass_count"              in r
            assert "newly_passing_candidate_ids"   in r
            assert "remaining_top_failure_reasons" in r

    def test_no_production_threshold_mutation(self):
        """DEFAULT_FILTER_CONFIG must not be modified by relaxed preview."""
        original_oos_sharpe = DEFAULT_FILTER_CONFIG["min_oos_sharpe"]
        c = self._make_borderline_candidate("x", sharpe=0.75)
        compute_relaxed_preview([c])
        assert DEFAULT_FILTER_CONFIG["min_oos_sharpe"] == original_oos_sharpe

    def test_no_candidate_promotion_from_preview(self):
        """compute_relaxed_preview must not mutate candidate dicts."""
        c = self._make_borderline_candidate("z", sharpe=0.75)
        original_status = c.get("filter_passed")
        compute_relaxed_preview([c])
        assert c.get("filter_passed") == original_status

    def test_passed_candidates_excluded_from_newly_passing(self):
        """Already-passed candidates should not appear in newly_passing_candidate_ids."""
        passed = {
            **self._make_borderline_candidate("already_passed", sharpe=1.5),
            "filter_passed": 1,
        }
        results = compute_relaxed_preview([passed])
        for r in results.values():
            assert "already_passed" not in r["newly_passing_candidate_ids"]

    def test_remaining_failures_populated_when_not_all_pass(self):
        # Candidate fails sharpe AND profit_factor; scenario A only relaxes sharpe
        pm = {
            "train":      {"total_return": 0.3, "sharpe": 1.5, "start": "2020-01-01", "end": "2023-12-31", "period": "train"},
            "validation": {"total_return": 0.1, "sharpe": 1.0, "start": "2024-01-01", "end": "2024-12-31", "period": "validation"},
            "oos":        {"total_return": 0.05, "sharpe": 0.8, "start": "2025-01-01", "end": "2026-06-20", "period": "oos"},
        }
        fm = {
            "total_trades": 50, "max_drawdown": -0.10,
            "sharpe": 0.75, "profit_factor": 0.9,  # both below threshold
            "cagr": 0.10, "total_return": 0.20,
        }
        c = {
            **_candidate("multi", sharpe=0.75, profit_factor=0.9),
            "period_metrics": json.dumps(pm),
            "full_metrics": json.dumps(fm),
        }
        results = compute_relaxed_preview([c])
        # Scenario A relaxes sharpe → candidate still fails on profit_factor
        remaining = results["A"]["remaining_top_failure_reasons"]
        rule_names = [r["rule_name"] for r in remaining]
        assert "min_profit_factor" in rule_names
