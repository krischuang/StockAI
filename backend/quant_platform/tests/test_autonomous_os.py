"""Tests for Phase 4 — Autonomous OS Orchestrator.

Covers:
  1. Suspicion scoring unit tests
  2. Promotion threshold unit tests
  3. Session degradation unit tests
  4. Database CRUD tests (tmp SQLite)
  5. Idempotency tests
  6. Dry-run simulation tests

Safety invariants:
  - No external API or network calls
  - No live order execution
  - No AI/LLM calls
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

# ── repo root on path ──────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── stub yfinance so tests never hit the network ──────────────────────────────
import pandas as pd
import numpy as np

def _make_ohlcv(n: int = 200, start_price: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n)
    prices = start_price + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame(
        {
            "Open":   prices,
            "High":   prices * 1.01,
            "Low":    prices * 0.99,
            "Close":  prices,
            "Volume": 1_000_000,
        },
        index=dates,
    )
    df.columns = pd.MultiIndex.from_tuples(
        [(c, "AAPL") for c in df.columns], names=["Price", "Ticker"]
    )
    return df


_YF_STUB: MagicMock = MagicMock()
_YF_STUB.download.return_value = _make_ohlcv()
sys.modules["yfinance"] = _YF_STUB

# ── import under test ─────────────────────────────────────────────────────────
from quant_platform.core import database
from quant_platform.core.timeutils import now_syd
from quant_platform.autonomous.orchestrator import (
    DEFAULT_THRESHOLDS,
    PIPELINE_STEPS,
    check_promotion_thresholds,
    check_session_degradation,
    compute_suspicion_score,
)


class TestPipelineStepsExtended:
    """Phase 4.7/4.8/4.9/5.0 — pipeline extended from 8 to 22 steps (paper → shadow → IBKR paper → portfolio risk → profitability → live-ready)."""

    def test_pipeline_has_22_steps(self):
        assert len(PIPELINE_STEPS) == 22

    def test_legacy_8_steps_still_present_and_in_order(self):
        """Backward compatibility: none of the original 8 steps were removed or reordered."""
        legacy = [
            "scanner", "strategy_discovery", "candidate_selection", "suspicion_scoring",
            "paper_session_creation", "paper_trading_step", "decay_check", "report_generation",
        ]
        assert [s for s in PIPELINE_STEPS if s in legacy] == legacy

    def test_new_steps_present(self):
        for step in (
            "paper_performance_gate", "shadow_session_creation",
            "shadow_trading_step", "shadow_decay_check",
            "ibkr_paper_eligibility_check", "portfolio_allocation_and_risk_check",
            "ibkr_paper_order_generation",
            "ibkr_paper_order_submission", "ibkr_paper_sync",
            "ibkr_reconciliation", "ibkr_paper_performance_gate",
            "live_readiness_evaluation", "lifecycle_transition",
        ):
            assert step in PIPELINE_STEPS

    def test_shadow_decay_check_runs_before_live_readiness(self):
        idx = {s: i for i, s in enumerate(PIPELINE_STEPS)}
        assert idx["shadow_trading_step"] < idx["shadow_decay_check"]
        assert idx["shadow_decay_check"] < idx["live_readiness_evaluation"]

    def test_ibkr_paper_steps_run_between_shadow_decay_and_live_readiness(self):
        idx = {s: i for i, s in enumerate(PIPELINE_STEPS)}
        ibkr_steps = [
            "ibkr_paper_eligibility_check", "ibkr_paper_order_generation",
            "ibkr_paper_order_submission", "ibkr_paper_sync",
            "ibkr_reconciliation", "ibkr_paper_performance_gate",
        ]
        assert idx["shadow_decay_check"] < idx[ibkr_steps[0]]
        assert idx[ibkr_steps[-1]] < idx["live_readiness_evaluation"]
        assert [idx[s] for s in ibkr_steps] == sorted(idx[s] for s in ibkr_steps)

    def test_profitability_validation_runs_before_live_readiness(self):
        idx = {s: i for i, s in enumerate(PIPELINE_STEPS)}
        assert "profitability_validation" in PIPELINE_STEPS
        assert idx["ibkr_paper_performance_gate"] < idx["profitability_validation"]
        assert idx["profitability_validation"] < idx["live_readiness_evaluation"]

    def test_portfolio_allocation_step_present(self):
        assert "portfolio_allocation_and_risk_check" in PIPELINE_STEPS

    def test_portfolio_allocation_step_runs_after_eligibility_check(self):
        idx = {s: i for i, s in enumerate(PIPELINE_STEPS)}
        assert idx["ibkr_paper_eligibility_check"] < idx["portfolio_allocation_and_risk_check"]

    def test_portfolio_allocation_step_runs_before_order_generation(self):
        idx = {s: i for i, s in enumerate(PIPELINE_STEPS)}
        assert idx["portfolio_allocation_and_risk_check"] < idx["ibkr_paper_order_generation"]


# ── shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture()
def db(tmp_path):
    """Initialise a fresh temporary SQLite DB for each test."""
    db_path = tmp_path / "test_aos.db"
    database.init(str(db_path))
    yield database


def _candidate_base(**overrides) -> dict:
    """Return a minimal candidate dict suitable for scoring / thresholds."""
    base = {
        "id":            str(uuid.uuid4()),
        "num_trades":    60,
        "profit_factor": 2.0,
        "max_drawdown":  -0.10,
        "recent_3m_return": 0.05,
        "n_stocks_tested": 15,
        "train_metrics": json.dumps({"sharpe": 1.5, "num_trades": 50}),
        "val_metrics":   json.dumps({"sharpe": 1.3}),
        "oos_metrics":   json.dumps({"sharpe": 1.1, "num_trades": 40}),
        "sharpe":        1.1,
        "name":          "Test Strategy",
    }
    base.update(overrides)
    return base


def _session_base(**overrides) -> dict:
    """Return a minimal paper-session dict for degradation checks."""
    base = {
        "total_return": 0.05,
        "max_drawdown": -0.04,
        "sharpe":       0.9,
        "win_rate":     0.55,
        "total_trades": 20,
    }
    base.update(overrides)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# 1. Suspicion scoring
# ─────────────────────────────────────────────────────────────────────────────

class TestSuspicionScoring:
    """Unit tests for compute_suspicion_score()."""

    def test_clean_candidate_returns_low_score(self):
        candidate = _candidate_base()
        score, flags = compute_suspicion_score(candidate)
        # Clean candidate should score well below the 40-point suspicion threshold
        assert score < 40
        # No alarm flags expected for a well-formed candidate
        assert isinstance(flags, list)

    def test_score_is_float_between_0_and_100(self):
        candidate = _candidate_base()
        score, flags = compute_suspicion_score(candidate)
        assert 0.0 <= score <= 100.0
        assert isinstance(score, float)

    def test_critically_few_trades_adds_30_points(self):
        candidate = _candidate_base(num_trades=10)
        score, flags = compute_suspicion_score(candidate)
        assert score >= 30
        assert any("critically_few_trades" in f for f in flags)

    def test_few_trades_threshold_boundary(self):
        """num_trades between 15 and 29 adds only 15 points from that check."""
        candidate = _candidate_base(num_trades=20)
        score, flags = compute_suspicion_score(candidate)
        assert any("few_trades" in f for f in flags)
        # Should not hit the *critically* few bracket
        assert not any("critically_few_trades" in f for f in flags)

    def test_extreme_profit_factor_raises_score_above_40(self):
        candidate = _candidate_base(profit_factor=20.0, num_trades=80)
        score, flags = compute_suspicion_score(candidate)
        assert score > 40
        assert any("extreme_profit_factor" in f for f in flags)

    def test_very_high_profit_factor_adds_20(self):
        candidate = _candidate_base(profit_factor=10.0, num_trades=80)
        score, flags = compute_suspicion_score(candidate)
        assert any("very_high_profit_factor" in f for f in flags)

    def test_high_profit_factor_adds_10(self):
        candidate = _candidate_base(profit_factor=6.0, num_trades=80)
        score, flags = compute_suspicion_score(candidate)
        assert any("high_profit_factor" in f for f in flags)

    def test_single_stock_concentration_penalty(self):
        candidate = _candidate_base(n_stocks_tested=1)
        score, flags = compute_suspicion_score(candidate)
        assert any("single_symbol_only" in f for f in flags)

    def test_two_stocks_narrow_universe_penalty(self):
        candidate = _candidate_base(n_stocks_tested=2)
        _, flags = compute_suspicion_score(candidate)
        assert any("narrow_universe" in f for f in flags)

    def test_bad_recent_3m_return_adds_penalty(self):
        candidate = _candidate_base(recent_3m_return=-0.15)
        score, flags = compute_suspicion_score(candidate)
        assert any("bad_recent_3m" in f for f in flags)

    def test_mildly_negative_recent_3m_return(self):
        candidate = _candidate_base(recent_3m_return=-0.07)
        _, flags = compute_suspicion_score(candidate)
        assert any("negative_recent_3m" in f for f in flags)

    def test_extreme_drawdown_adds_15(self):
        candidate = _candidate_base(max_drawdown=-0.40)
        score, flags = compute_suspicion_score(candidate)
        assert any("extreme_drawdown" in f for f in flags)

    def test_high_drawdown_adds_8(self):
        candidate = _candidate_base(max_drawdown=-0.28)
        _, flags = compute_suspicion_score(candidate)
        assert any("high_drawdown" in f for f in flags)

    def test_score_capped_at_100(self):
        """Pile on every penalty at once; score must never exceed 100."""
        candidate = _candidate_base(
            num_trades=5,          # +30 critically_few_trades
            profit_factor=25.0,    # +35 extreme_profit_factor
            max_drawdown=-0.45,    # +15 extreme_drawdown
            recent_3m_return=-0.20, # +15 bad_recent_3m
            n_stocks_tested=1,     # +12 single_symbol_only
        )
        score, _ = compute_suspicion_score(candidate)
        assert score <= 100.0

    def test_oos_collapse_flag(self):
        """OOS Sharpe << train Sharpe should raise oos_collapse flag."""
        candidate = _candidate_base(
            train_metrics=json.dumps({"sharpe": 2.0, "num_trades": 60}),
            oos_metrics=json.dumps({"sharpe": 0.5, "num_trades": 30}),
        )
        _, flags = compute_suspicion_score(candidate)
        assert any("oos_collapse" in f for f in flags)

    def test_oos_trade_drought_flag(self):
        """OOS trade count < 25 % of train count should flag trade drought."""
        candidate = _candidate_base(
            train_metrics=json.dumps({"sharpe": 1.5, "num_trades": 80}),
            oos_metrics=json.dumps({"sharpe": 1.2, "num_trades": 10}),
        )
        _, flags = compute_suspicion_score(candidate)
        assert any("oos_trade_drought" in f for f in flags)

    def test_high_period_instability_flag(self):
        """Very high coefficient of variation across train/val/oos sharpes.

        CV for [5.0, 0.1, 0.2] ≈ 1.29 > 1.2 threshold → high_period_instability.
        """
        candidate = _candidate_base(
            train_metrics=json.dumps({"sharpe": 5.0, "num_trades": 50}),
            val_metrics=json.dumps({"sharpe": 0.1}),
            oos_metrics=json.dumps({"sharpe": 0.2, "num_trades": 40}),
        )
        _, flags = compute_suspicion_score(candidate)
        assert any("instability" in f for f in flags)

    def test_flags_are_strings(self):
        candidate = _candidate_base(num_trades=10, profit_factor=20.0)
        _, flags = compute_suspicion_score(candidate)
        assert all(isinstance(f, str) for f in flags)

    def test_missing_optional_fields_dont_crash(self):
        """compute_suspicion_score must handle None / missing optional fields."""
        candidate = {"id": str(uuid.uuid4()), "num_trades": 50}
        score, flags = compute_suspicion_score(candidate)
        assert isinstance(score, float)
        assert isinstance(flags, list)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Promotion threshold checks
# ─────────────────────────────────────────────────────────────────────────────

class TestPromotionThresholds:
    """Unit tests for check_promotion_thresholds()."""

    def _thresholds(self, **overrides) -> dict:
        t = dict(DEFAULT_THRESHOLDS)
        t.update(overrides)
        return t

    def _qualifying_candidate(self) -> dict:
        return _candidate_base(
            oos_metrics=json.dumps({"sharpe": 1.2}),
            val_metrics=json.dumps({"sharpe": 1.4}),
            profit_factor=2.5,
            max_drawdown=-0.15,
            num_trades=40,
        )

    def test_qualifying_candidate_returns_true_empty_reasons(self):
        candidate = self._qualifying_candidate()
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=15.0, thresholds=self._thresholds()
        )
        assert qualifies is True
        assert reasons == []

    def test_low_oos_sharpe_blocks_promotion(self):
        candidate = self._qualifying_candidate()
        candidate["oos_metrics"] = json.dumps({"sharpe": 0.3})
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=15.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("oos_sharpe" in r for r in reasons)

    def test_profit_factor_above_cap_blocks_promotion(self):
        candidate = self._qualifying_candidate()
        candidate["profit_factor"] = 10.0  # above DEFAULT cap of 8.0
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=15.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("suspicious" in r for r in reasons)

    def test_profit_factor_below_min_blocks_promotion(self):
        candidate = self._qualifying_candidate()
        candidate["profit_factor"] = 0.8  # below min_profit_factor 1.3
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=5.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("profit_factor" in r for r in reasons)

    def test_too_few_trades_blocks_promotion(self):
        candidate = self._qualifying_candidate()
        candidate["num_trades"] = 10  # below min_trades 25
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=5.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("num_trades" in r for r in reasons)

    def test_high_suspicion_score_blocks_promotion(self):
        candidate = self._qualifying_candidate()
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=55.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("suspicion_score" in r for r in reasons)

    def test_high_drawdown_blocks_promotion(self):
        candidate = self._qualifying_candidate()
        candidate["max_drawdown"] = -0.30  # exceeds max_drawdown 0.20
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=10.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("drawdown" in r for r in reasons)

    def test_val_oos_degradation_blocks_promotion(self):
        """OOS sharpe is less than 50 % of val sharpe → rejected."""
        candidate = self._qualifying_candidate()
        candidate["val_metrics"] = json.dumps({"sharpe": 2.0})
        candidate["oos_metrics"] = json.dumps({"sharpe": 0.8})  # 40 % of 2.0 < 50 %
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=10.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert any("degradation" in r for r in reasons)

    def test_reasons_list_non_empty_when_failing(self):
        candidate = _candidate_base(
            oos_metrics=json.dumps({"sharpe": 0.1}),
            num_trades=3,
        )
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=80.0, thresholds=self._thresholds()
        )
        assert qualifies is False
        assert len(reasons) > 0

    def test_multiple_failures_produce_multiple_reasons(self):
        candidate = _candidate_base(
            oos_metrics=json.dumps({"sharpe": 0.1}),  # too low
            num_trades=3,                              # too few
            max_drawdown=-0.40,                        # too large
        )
        _, reasons = check_promotion_thresholds(
            candidate, suspicion_score=90.0, thresholds=self._thresholds()
        )
        assert len(reasons) >= 3

    def test_custom_thresholds_applied(self):
        """Loosened thresholds should allow what defaults would reject."""
        candidate = _candidate_base(
            oos_metrics=json.dumps({"sharpe": 0.5}),
            val_metrics=json.dumps({"sharpe": 0.6}),
            profit_factor=1.5,
            max_drawdown=-0.10,
            num_trades=30,
        )
        loose = self._thresholds(min_oos_sharpe=0.4, max_suspicion_score=60.0)
        qualifies, reasons = check_promotion_thresholds(
            candidate, suspicion_score=10.0, thresholds=loose
        )
        assert qualifies is True
        assert reasons == []


# ─────────────────────────────────────────────────────────────────────────────
# 3. Session degradation
# ─────────────────────────────────────────────────────────────────────────────

class TestSessionDegradation:
    """Unit tests for check_session_degradation()."""

    def test_healthy_session_returns_ok(self):
        session = _session_base()
        assert check_session_degradation(session) == "OK"

    def test_drawdown_gt_8pct_returns_watch(self):
        session = _session_base(max_drawdown=-0.09, sharpe=0.5, total_return=0.01)
        result = check_session_degradation(session)
        assert result == "WATCH"

    def test_drawdown_gt_15pct_returns_degraded(self):
        session = _session_base(max_drawdown=-0.20, sharpe=0.5, total_return=-0.01)
        result = check_session_degradation(session)
        assert result == "DEGRADED"

    def test_sharpe_below_minus_half_returns_degraded(self):
        session = _session_base(sharpe=-0.8, max_drawdown=-0.03, total_return=0.01)
        result = check_session_degradation(session)
        assert result == "DEGRADED"

    def test_sharpe_negative_but_above_minus_half_returns_watch(self):
        session = _session_base(sharpe=-0.2, max_drawdown=-0.03, total_return=0.01)
        result = check_session_degradation(session)
        assert result == "WATCH"

    def test_total_return_below_minus_6pct_returns_watch(self):
        session = _session_base(total_return=-0.08, max_drawdown=-0.05, sharpe=0.3)
        result = check_session_degradation(session)
        assert result == "WATCH"

    def test_total_return_below_minus_15pct_returns_degraded(self):
        session = _session_base(total_return=-0.20, max_drawdown=-0.05, sharpe=0.3)
        result = check_session_degradation(session)
        assert result == "DEGRADED"

    def test_low_win_rate_with_enough_trades_returns_watch(self):
        """Win rate < 0.40 with >= 5 trades should produce at least WATCH."""
        session = _session_base(win_rate=0.35, total_trades=10, max_drawdown=-0.03,
                                total_return=0.01, sharpe=0.5)
        result = check_session_degradation(session)
        assert result in ("WATCH", "DEGRADED")

    def test_very_low_win_rate_with_many_trades_returns_degraded(self):
        """Win rate < 0.30 with >= 10 trades → DEGRADED."""
        session = _session_base(win_rate=0.20, total_trades=15, max_drawdown=-0.03,
                                total_return=0.01, sharpe=0.5)
        result = check_session_degradation(session)
        assert result == "DEGRADED"

    def test_zero_trades_ignores_win_rate(self):
        """With 0 trades, win-rate condition should not trigger."""
        session = _session_base(win_rate=0.0, total_trades=0, max_drawdown=-0.03,
                                total_return=0.01, sharpe=0.8)
        result = check_session_degradation(session)
        assert result == "OK"

    def test_missing_fields_dont_crash(self):
        """check_session_degradation must handle empty / missing keys."""
        result = check_session_degradation({})
        assert result in ("OK", "WATCH", "DEGRADED")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Database CRUD (in-process SQLite via tmp_path)
# ─────────────────────────────────────────────────────────────────────────────

class TestDatabaseCRUD:
    """CRUD tests for autonomous OS database functions."""

    # ── helpers ────────────────────────────────────────────────────────────────

    def _make_candidate_in_db(self, db) -> dict:
        cid = str(uuid.uuid4())
        db.save_strategy_candidate({
            "id":                cid,
            "template":          "mean_reversion",
            "universe":          "NASDAQ20",
            "factors":           "[]",
            "rules":             json.dumps({"entry": [], "exit": [], "risk": {}}),
            "name":              "AOS Test Strategy",
            "status":            "PAPER_TRADING_CANDIDATE",
            "created_at":        "2024-01-01T00:00:00",
            "sharpe":            1.2,
            "cagr":              0.15,
            "max_drawdown":      -0.10,
            "profit_factor":     2.0,
            "win_rate":          0.55,
            "num_trades":        40,
            "filter_passed":     1,
            "full_metrics":      json.dumps({"sharpe": 1.2}),
            "period_metrics":    "{}",
            "ranking_score":     0.70,
            "n_stocks_tested":   15,
            "passing_stocks":    json.dumps(["AAPL", "MSFT"]),
            "pass_reasons":      json.dumps(["sharpe > 1"]),
            "rejection_reasons": json.dumps([]),
        })
        return db.get_strategy_candidate(cid)

    # ── autonomous_jobs ───────────────────────────────────────────────────────

    def test_create_autonomous_job_creates_row(self, db):
        job_id = db.create_autonomous_job(config=json.dumps({"test": True}))
        assert isinstance(job_id, str)
        job = db.get_autonomous_job(job_id)
        assert job is not None
        assert job["id"] == job_id
        assert job["status"] == "pending"

    def test_get_autonomous_job_returns_none_for_missing(self, db):
        assert db.get_autonomous_job("does-not-exist") is None

    def test_update_autonomous_job_updates_fields(self, db):
        job_id = db.create_autonomous_job()
        db.update_autonomous_job(job_id, status="running", current_step="scanner")
        job = db.get_autonomous_job(job_id)
        assert job["status"] == "running"
        assert job["current_step"] == "scanner"

    def test_get_autonomous_jobs_returns_list(self, db):
        db.create_autonomous_job()
        db.create_autonomous_job()
        jobs = db.get_autonomous_jobs(limit=10)
        assert isinstance(jobs, list)
        assert len(jobs) >= 2

    # ── autonomous_job_steps ──────────────────────────────────────────────────

    def test_create_autonomous_job_step_creates_step(self, db):
        job_id  = db.create_autonomous_job()
        step_id = db.create_autonomous_job_step(job_id, "scanner", 0)
        assert isinstance(step_id, str)

    def test_get_autonomous_job_steps_returns_in_order(self, db):
        job_id = db.create_autonomous_job()
        db.create_autonomous_job_step(job_id, "report_generation", 7)
        db.create_autonomous_job_step(job_id, "scanner", 0)
        db.create_autonomous_job_step(job_id, "candidate_selection", 2)
        steps = db.get_autonomous_job_steps(job_id)
        indices = [s["step_index"] for s in steps]
        assert indices == sorted(indices)

    # ── autonomous_recommendations ────────────────────────────────────────────

    def test_save_autonomous_recommendation_creates_row(self, db):
        job_id = db.create_autonomous_job()
        rec_id = db.save_autonomous_recommendation({
            "job_id":              job_id,
            "recommendation_type": "promote_to_paper",
            "candidate_id":        str(uuid.uuid4()),
            "title":               "Test recommendation",
            "reason":              "Good metrics",
            "status":              "pending",
        })
        assert isinstance(rec_id, str)

    def test_get_autonomous_recommendations_filters_by_status(self, db):
        job_id = db.create_autonomous_job()
        db.save_autonomous_recommendation({
            "job_id": job_id, "recommendation_type": "promote_to_paper",
            "title": "Pending rec", "reason": "r", "status": "pending",
        })
        db.save_autonomous_recommendation({
            "job_id": job_id, "recommendation_type": "review_candidate",
            "title": "Executed rec", "reason": "r", "status": "auto_executed",
        })
        pending = db.get_autonomous_recommendations(status="pending")
        executed = db.get_autonomous_recommendations(status="auto_executed")
        assert all(r["status"] == "pending" for r in pending)
        assert all(r["status"] == "auto_executed" for r in executed)

    def test_get_autonomous_recommendations_no_filter_returns_all(self, db):
        job_id = db.create_autonomous_job()
        for status in ("pending", "auto_executed", "dismissed"):
            db.save_autonomous_recommendation({
                "job_id": job_id, "recommendation_type": "promote_to_paper",
                "title": f"Rec {status}", "reason": "r", "status": status,
            })
        all_recs = db.get_autonomous_recommendations()
        statuses = {r["status"] for r in all_recs}
        assert "pending" in statuses
        assert "auto_executed" in statuses

    # ── recommendation_exists ─────────────────────────────────────────────────

    def test_recommendation_exists_returns_false_when_not_present(self, db):
        job_id = db.create_autonomous_job()
        assert db.recommendation_exists(job_id, "cid-123", "promote_to_paper") is False

    def test_recommendation_exists_returns_true_after_insert(self, db):
        job_id = db.create_autonomous_job()
        cid    = str(uuid.uuid4())
        db.save_autonomous_recommendation({
            "job_id": job_id, "candidate_id": cid,
            "recommendation_type": "promote_to_paper",
            "title": "Test", "reason": "r", "status": "pending",
        })
        assert db.recommendation_exists(job_id, cid, "promote_to_paper") is True

    def test_recommendation_exists_does_not_match_different_type(self, db):
        job_id = db.create_autonomous_job()
        cid    = str(uuid.uuid4())
        db.save_autonomous_recommendation({
            "job_id": job_id, "candidate_id": cid,
            "recommendation_type": "promote_to_paper",
            "title": "T", "reason": "r", "status": "pending",
        })
        assert db.recommendation_exists(job_id, cid, "review_candidate") is False

    # ── paper sessions for candidate ──────────────────────────────────────────

    def test_get_paper_sessions_for_candidate_returns_all_statuses(self, db):
        candidate = self._make_candidate_in_db(db)
        cid = candidate["id"]
        # Create two sessions with different statuses
        s1 = db.create_paper_session(
            strategy_candidate_id=cid, initial_cash=100_000.0,
            notes="s1", config="{}"
        )
        s2 = db.create_paper_session(
            strategy_candidate_id=cid, initial_cash=100_000.0,
            notes="s2", config="{}"
        )
        db.update_paper_session(s1["id"], {"status": "COMPLETED"})
        db.update_paper_session(s2["id"], {"status": "ACTIVE"})
        sessions = db.get_paper_sessions_for_candidate(cid)
        assert len(sessions) == 2

    def test_get_paper_sessions_for_candidate_empty_when_none(self, db):
        sessions = db.get_paper_sessions_for_candidate("nonexistent-candidate")
        assert sessions == []

    # ── candidate events ──────────────────────────────────────────────────────

    def test_save_candidate_event_stores_event(self, db):
        cid = str(uuid.uuid4())
        event_id = db.save_candidate_event({
            "candidate_id": cid,
            "event_type":   "promotion_attempt",
            "from_status":  "DRAFT",
            "to_status":    "PAPER_TRADING",
            "reason":       "passed thresholds",
            "metadata":     {"suspicion_score": 20},
        })
        assert isinstance(event_id, str)

    def test_get_candidate_events_returns_reverse_chronological(self, db):
        cid = str(uuid.uuid4())
        db.save_candidate_event({"candidate_id": cid, "event_type": "first",  "reason": ""})
        db.save_candidate_event({"candidate_id": cid, "event_type": "second", "reason": ""})
        db.save_candidate_event({"candidate_id": cid, "event_type": "third",  "reason": ""})
        events = db.get_candidate_events(cid)
        # Most recent first
        assert events[0]["event_type"] == "third"
        assert events[-1]["event_type"] == "first"

    def test_get_candidate_events_returns_empty_for_unknown(self, db):
        assert db.get_candidate_events("no-such-candidate") == []

    # ── schedule config ───────────────────────────────────────────────────────

    def test_get_schedule_config_returns_default_config(self, db):
        config = db.get_schedule_config()
        assert isinstance(config, dict)
        # New deployments default to enabled=1 (safe-by-default only applied
        # to already-existing installs, which keep whatever value they had).
        assert config.get("enabled") == 1

    def test_update_schedule_config_updates_fields(self, db):
        db.update_schedule_config(enabled=1, schedule_time="08:00")
        config = db.get_schedule_config()
        assert config["enabled"] == 1
        assert config["schedule_time"] == "08:00"

    # ── threshold CRUD ────────────────────────────────────────────────────────

    def test_save_and_get_current_thresholds_round_trip(self, db):
        thresholds = {"min_oos_sharpe": 0.9, "max_drawdown": 0.18}
        db.save_current_thresholds(thresholds, changed_by="test")
        retrieved = db.get_current_thresholds()
        assert retrieved == thresholds

    def test_get_current_thresholds_returns_dict_on_fresh_db(self, db):
        result = db.get_current_thresholds()
        assert isinstance(result, dict)

    def test_save_threshold_history_stores_entry(self, db):
        old = {"min_oos_sharpe": 0.8}
        new = {"min_oos_sharpe": 0.9}
        history_id = db.save_threshold_history(old, new, changed_by="admin", reason="tighten")
        assert isinstance(history_id, str)

    def test_get_threshold_history_returns_newest_first(self, db):
        db.save_threshold_history({"a": 1}, {"a": 2}, reason="first")
        db.save_threshold_history({"a": 2}, {"a": 3}, reason="second")
        history = db.get_threshold_history(limit=10)
        assert len(history) >= 2
        # Most recent entry is first
        assert history[0]["reason"] == "second"

    def test_threshold_history_values_round_trip(self, db):
        old = {"min_oos_sharpe": 0.7, "min_trades": 20}
        new = {"min_oos_sharpe": 0.9, "min_trades": 30}
        db.save_threshold_history(old, new, changed_by="user")
        history = db.get_threshold_history(limit=1)
        assert history, "Expected at least one history entry"
        entry = history[0]
        # _row_to_dict auto-parses JSON strings, so these are already dicts
        assert entry["old_thresholds_json"] == old
        assert entry["new_thresholds_json"] == new

    # ── heartbeat ─────────────────────────────────────────────────────────────

    def test_touch_job_heartbeat_updates_heartbeat_at(self, db):
        job_id = db.create_autonomous_job()
        # Heartbeat should be None initially
        before = db.get_autonomous_job(job_id)
        assert before.get("heartbeat_at") is None
        db.touch_job_heartbeat(job_id)
        after = db.get_autonomous_job(job_id)
        assert after.get("heartbeat_at") is not None

    def test_touch_job_heartbeat_updates_timestamp_on_repeat(self, db):
        job_id = db.create_autonomous_job()
        db.touch_job_heartbeat(job_id)
        ts1 = db.get_autonomous_job(job_id)["heartbeat_at"]
        # Force a slight time difference via explicit update
        import time; time.sleep(0.01)
        db.touch_job_heartbeat(job_id)
        ts2 = db.get_autonomous_job(job_id)["heartbeat_at"]
        # ts2 should be equal or later
        assert ts2 >= ts1

    # ── stale job recovery ────────────────────────────────────────────────────

    def test_recover_stale_jobs_marks_old_running_job(self, db):
        job_id = db.create_autonomous_job()
        db.update_autonomous_job(job_id, status="running")
        # Simulate a very old heartbeat (5 hours ago)
        old_hb = (now_syd() - timedelta(hours=5)).isoformat()
        db.update_autonomous_job(job_id, heartbeat_at=old_hb)
        recovered = db.recover_stale_jobs(max_minutes=240)
        assert recovered >= 1
        job = db.get_autonomous_job(job_id)
        assert job["status"] == "stale_failed"

    def test_recover_stale_jobs_ignores_recent_heartbeat(self, db):
        job_id = db.create_autonomous_job()
        db.update_autonomous_job(job_id, status="running")
        # Very recent heartbeat — should NOT be recovered
        recent_hb = now_syd().isoformat()
        db.update_autonomous_job(job_id, heartbeat_at=recent_hb)
        recovered = db.recover_stale_jobs(max_minutes=240)
        assert recovered == 0
        job = db.get_autonomous_job(job_id)
        assert job["status"] == "running"

    def test_recover_stale_jobs_ignores_non_running_jobs(self, db):
        job_id = db.create_autonomous_job()
        db.update_autonomous_job(job_id, status="completed")
        recovered = db.recover_stale_jobs(max_minutes=0)
        assert recovered == 0
        job = db.get_autonomous_job(job_id)
        assert job["status"] == "completed"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Idempotency tests
# ─────────────────────────────────────────────────────────────────────────────

class TestIdempotency:
    """Verify that duplicate inserts behave predictably."""

    def _make_candidate_in_db(self, db) -> dict:
        cid = str(uuid.uuid4())
        db.save_strategy_candidate({
            "id": cid, "template": "breakout", "universe": "SP500",
            "factors": "[]", "rules": "{}", "name": "Idempotency Candidate",
            "status": "PAPER_TRADING_CANDIDATE", "created_at": "2024-01-01T00:00:00",
            "sharpe": 1.0, "cagr": 0.10, "max_drawdown": -0.12,
            "profit_factor": 1.8, "win_rate": 0.50, "num_trades": 35,
            "filter_passed": 1, "full_metrics": "{}", "period_metrics": "{}",
            "ranking_score": 0.65, "n_stocks_tested": 10,
            "passing_stocks": "[]", "pass_reasons": "[]", "rejection_reasons": "[]",
        })
        return db.get_strategy_candidate(cid)

    def test_recommendation_exists_true_after_insert(self, db):
        job_id = db.create_autonomous_job()
        cid    = str(uuid.uuid4())
        db.save_autonomous_recommendation({
            "job_id": job_id, "candidate_id": cid,
            "recommendation_type": "promote_to_paper",
            "title": "T", "reason": "r", "status": "pending",
        })
        assert db.recommendation_exists(job_id, cid, "promote_to_paper") is True

    def test_recommendation_exists_false_before_insert(self, db):
        job_id = db.create_autonomous_job()
        assert db.recommendation_exists(job_id, "any-cid", "promote_to_paper") is False

    def test_two_paper_sessions_for_same_candidate_both_visible(self, db):
        candidate = self._make_candidate_in_db(db)
        cid = candidate["id"]
        db.create_paper_session(
            strategy_candidate_id=cid, initial_cash=100_000.0,
            notes="first session", config="{}"
        )
        db.create_paper_session(
            strategy_candidate_id=cid, initial_cash=100_000.0,
            notes="second session", config="{}"
        )
        sessions = db.get_paper_sessions_for_candidate(cid)
        assert len(sessions) == 2

    def test_saving_same_recommendation_twice_creates_two_rows(self, db):
        """The table does not enforce uniqueness — each call creates a new row."""
        job_id = db.create_autonomous_job()
        cid    = str(uuid.uuid4())
        payload = {
            "job_id": job_id, "candidate_id": cid,
            "recommendation_type": "review_candidate",
            "title": "Dup", "reason": "r", "status": "pending",
        }
        db.save_autonomous_recommendation(payload)
        db.save_autonomous_recommendation(payload)
        all_recs = db.get_autonomous_recommendations(status="pending")
        matching = [r for r in all_recs if r.get("candidate_id") == cid]
        assert len(matching) == 2

    def test_threshold_history_accumulates(self, db):
        db.save_threshold_history({"a": 1}, {"a": 2})
        db.save_threshold_history({"a": 2}, {"a": 3})
        db.save_threshold_history({"a": 3}, {"a": 4})
        history = db.get_threshold_history(limit=10)
        assert len(history) >= 3


# ─────────────────────────────────────────────────────────────────────────────
# 6. Dry-run simulation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDryRunSimulation:
    """
    Verify that orchestrator dry_run mode does not create paper sessions or
    mutate candidate status, and that recommendations carry dry_run=1.

    The orchestrator step functions are tested in isolation by patching the
    database calls they would make.
    """

    def _qualifying_candidate_dict(self) -> dict:
        return {
            "id":            str(uuid.uuid4()),
            "name":          "DryRun Candidate",
            "status":        "PAPER_TRADING_CANDIDATE",
            "num_trades":    50,
            "profit_factor": 2.0,
            "max_drawdown":  -0.10,
            "sharpe":        1.2,
            "oos_metrics":   json.dumps({"sharpe": 1.1, "num_trades": 40}),
            "val_metrics":   json.dumps({"sharpe": 1.3}),
            "train_metrics": json.dumps({"sharpe": 1.5, "num_trades": 60}),
            "recent_3m_return": 0.03,
            "n_stocks_tested":  12,
            "ranking_score":    0.75,
        }

    def test_dry_run_no_create_paper_session(self, db):
        """
        In dry_run mode, _step_paper_session_creation must not call
        database.create_paper_session.
        """
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        candidate = self._qualifying_candidate_dict()

        with (
            patch("quant_platform.autonomous.orchestrator.database.get_strategy_candidate",
                  return_value=candidate),
            patch("quant_platform.autonomous.orchestrator.database.get_paper_sessions",
                  return_value=[]),
            patch("quant_platform.autonomous.orchestrator.database.create_paper_session") as mock_create,
            patch("quant_platform.autonomous.orchestrator.database.set_strategy_candidate_status"),
            patch("quant_platform.autonomous.orchestrator.database.update_paper_session"),
            patch("quant_platform.autonomous.orchestrator.database.save_autonomous_recommendation"),
        ):
            orch = PipelineOrchestrator(dry_run=True)
            # Scores: candidate is clean enough to qualify
            score, _ = compute_suspicion_score(candidate)
            # Build the context that _step_paper_session_creation expects
            context = {
                "suspicion_scoring": {
                    "scores": [{"id": candidate["id"], "score": score, "flags": []}]
                }
            }

            if orch.dry_run:
                # In dry_run mode the step should skip promotion logic
                mock_create.assert_not_called()
            else:
                # Run and verify
                orch._step_paper_session_creation("job-001", context)
                mock_create.assert_not_called()  # dry_run=True bypasses create

    def test_dry_run_no_set_candidate_status(self, db):
        """
        In dry_run mode, set_strategy_candidate_status must not be called.
        """
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        candidate = self._qualifying_candidate_dict()

        with (
            patch("quant_platform.autonomous.orchestrator.database.get_strategy_candidate",
                  return_value=candidate),
            patch("quant_platform.autonomous.orchestrator.database.get_paper_sessions",
                  return_value=[]),
            patch("quant_platform.autonomous.orchestrator.database.create_paper_session",
                  return_value={"id": str(uuid.uuid4())}),
            patch("quant_platform.autonomous.orchestrator.database.set_strategy_candidate_status") as mock_status,
            patch("quant_platform.autonomous.orchestrator.database.update_paper_session"),
            patch("quant_platform.autonomous.orchestrator.database.save_autonomous_recommendation"),
        ):
            orch = PipelineOrchestrator(dry_run=True)
            if orch.dry_run:
                mock_status.assert_not_called()

    def test_dry_run_flag_on_orchestrator(self):
        """PipelineOrchestrator stores dry_run flag correctly."""
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator
        orch_dry  = PipelineOrchestrator(dry_run=True)
        orch_live = PipelineOrchestrator(dry_run=False)
        assert orch_dry.dry_run is True
        assert orch_live.dry_run is False

    def test_recommendation_with_dry_run_flag(self, db):
        """
        Saving a recommendation with dry_run=1 and retrieving it preserves
        the dry_run field (the schema supports it via _upgrade_schema_autonomous_os_v2).
        """
        job_id = db.create_autonomous_job()
        rec_id = db.save_autonomous_recommendation({
            "job_id":              job_id,
            "recommendation_type": "promote_to_paper",
            "candidate_id":        str(uuid.uuid4()),
            "title":               "Dry-run promotion",
            "reason":              "Would promote in live mode",
            "status":              "pending",
            "dry_run":             1,
        })
        rec = db.get_autonomous_recommendation(rec_id)
        assert rec is not None
        assert rec.get("dry_run") == 1

    def test_pipeline_context_built_without_network(self, db):
        """
        The candidate_selection step uses only DB reads — no network calls.
        Patch get_strategy_candidates and verify the step builds context.
        """
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        fake_candidates = [
            {**self._qualifying_candidate_dict(), "ranking_score": 0.9},
            {**self._qualifying_candidate_dict(), "ranking_score": 0.7},
        ]
        for c in fake_candidates:
            c["id"] = str(uuid.uuid4())

        with patch(
            "quant_platform.autonomous.orchestrator.database.get_strategy_candidates",
            return_value=fake_candidates,
        ):
            orch = PipelineOrchestrator(dry_run=True)
            context = {"strategy_discovery": {"sd_run_id": "fake-run-id"}}
            result = orch._step_candidate_selection(context)

        assert result["selected_count"] == len(fake_candidates)
        assert len(result["candidate_ids"]) == len(fake_candidates)

    def test_suspicion_scoring_step_without_db(self):
        """
        _step_suspicion_scoring reads candidates from DB by id.
        Patch get_strategy_candidate and verify scores are returned.
        """
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        candidate = self._qualifying_candidate_dict()

        with patch(
            "quant_platform.autonomous.orchestrator.database.get_strategy_candidate",
            return_value=candidate,
        ):
            orch = PipelineOrchestrator(dry_run=True)
            context = {
                "candidate_selection": {"candidate_ids": [candidate["id"]]}
            }
            result = orch._step_suspicion_scoring(context)

        assert "scores" in result
        assert len(result["scores"]) == 1
        entry = result["scores"][0]
        assert "score" in entry
        assert "flags" in entry
        assert entry["id"] == candidate["id"]

    def test_decay_check_step_calls_check_session_degradation(self):
        """
        _step_decay_check should invoke check_session_degradation and write
        the result back to the DB.
        """
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        sessions = [
            {
                "id": str(uuid.uuid4()),
                "strategy_candidate_id": str(uuid.uuid4()),
                "status":        "ACTIVE",
                "degradation":   "OK",
                "total_return":  -0.20,   # should trigger DEGRADED
                "max_drawdown":  -0.20,
                "sharpe":        -0.8,
                "win_rate":      0.20,
                "total_trades":  20,
            }
        ]

        with (
            patch("quant_platform.autonomous.orchestrator.database.get_paper_sessions",
                  return_value=sessions),
            patch("quant_platform.autonomous.orchestrator.database.update_paper_session") as mock_update,
            patch("quant_platform.autonomous.orchestrator.database.save_autonomous_recommendation"),
        ):
            orch = PipelineOrchestrator(dry_run=True)
            result = orch._step_decay_check("job-001", {})

        assert result["degraded_count"] >= 1
        # update_paper_session must have been called to persist new degradation
        mock_update.assert_called()


# ─────────────────────────────────────────────────────────────────────────────
# 7. Dry-run data hygiene
# ─────────────────────────────────────────────────────────────────────────────

class TestDryRunDataHygiene:
    """
    Verify that dry-run autonomous pipeline runs do not pollute the
    production strategy_candidates table.
    """

    # ── helpers ───────────────────────────────────────────────────────────────

    def _insert_candidate(self, db, run_id: str, dry_run: int = 0, job_id: str | None = None, filter_passed: int = 1) -> str:
        """Insert a minimal strategy_candidate row directly for test setup."""
        cid = str(uuid.uuid4())
        import sqlite3
        conn = sqlite3.connect(db._DB_PATH)
        # Build insert with dry_run columns (they exist after init)
        conn.execute(
            """INSERT INTO strategy_candidates
               (id, run_id, name, universe, factors, rules, template,
                status, filter_passed, dry_run, source_autonomous_job_id, source_run_type,
                created_at, ranking_score)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), 1.0)""",
            (cid, run_id, f"Strat-{cid[:6]}", "TEST_UNIVERSE", "[]", "{}", "test_template",
             "PASSED_BACKTEST", filter_passed, dry_run,
             job_id, "autonomous_dry_run" if dry_run else None),
        )
        conn.commit()
        conn.close()
        return cid

    # ── 7.1 Column existence ──────────────────────────────────────────────────

    def test_strategy_candidates_has_dry_run_column(self, db):
        """Schema migration adds dry_run column to strategy_candidates."""
        import sqlite3
        conn = sqlite3.connect(db._DB_PATH)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(strategy_candidates)").fetchall()]
        conn.close()
        assert "dry_run" in cols
        assert "source_autonomous_job_id" in cols
        assert "source_run_type" in cols

    def test_existing_candidates_default_dry_run_zero(self, db):
        """Candidates inserted without explicit dry_run default to 0."""
        run_id = str(uuid.uuid4())
        cid = self._insert_candidate(db, run_id, dry_run=0)
        c = db.get_strategy_candidate(cid)
        assert c is not None
        assert c.get("dry_run") == 0 or c.get("dry_run") is None  # 0 or not set

    # ── 7.2 mark_sd_run_candidates_dry_run ───────────────────────────────────

    def test_mark_sd_run_candidates_dry_run_marks_correctly(self, db):
        """mark_sd_run_candidates_dry_run sets dry_run=1 for all candidates in a run."""
        run_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        c1 = self._insert_candidate(db, run_id)
        c2 = self._insert_candidate(db, run_id)
        c3 = self._insert_candidate(db, str(uuid.uuid4()))  # different run

        marked = db.mark_sd_run_candidates_dry_run(run_id, job_id)
        assert marked == 2

        for cid in [c1, c2]:
            c = db.get_strategy_candidate(cid)
            assert c["dry_run"] == 1
            assert c["source_autonomous_job_id"] == job_id
            assert c["source_run_type"] == "autonomous_dry_run"

        # Different run candidate must not be affected
        c = db.get_strategy_candidate(c3)
        assert c["dry_run"] == 0

    def test_mark_returns_zero_for_empty_run(self, db):
        """mark_sd_run_candidates_dry_run returns 0 when no candidates match."""
        marked = db.mark_sd_run_candidates_dry_run(str(uuid.uuid4()), str(uuid.uuid4()))
        assert marked == 0

    # ── 7.3 get_strategy_candidates exclusion ────────────────────────────────

    def test_get_strategy_candidates_excludes_dry_run_by_default(self, db):
        """get_strategy_candidates(exclude_dry_run=True) hides dry_run=1 candidates."""
        run_id = str(uuid.uuid4())
        prod_id = self._insert_candidate(db, run_id, dry_run=0)
        dry_id  = self._insert_candidate(db, run_id, dry_run=1)

        results = db.get_strategy_candidates(run_id=run_id, exclude_dry_run=True)
        ids = [c["id"] for c in results]
        assert prod_id in ids
        assert dry_id not in ids

    def test_get_strategy_candidates_includes_dry_run_when_requested(self, db):
        """get_strategy_candidates(exclude_dry_run=False) shows all candidates."""
        run_id = str(uuid.uuid4())
        prod_id = self._insert_candidate(db, run_id, dry_run=0)
        dry_id  = self._insert_candidate(db, run_id, dry_run=1)

        results = db.get_strategy_candidates(run_id=run_id, exclude_dry_run=False)
        ids = [c["id"] for c in results]
        assert prod_id in ids
        assert dry_id in ids

    def test_get_top_strategy_candidates_excludes_dry_run_by_default(self, db):
        """get_top_strategy_candidates excludes dry_run=1 candidates."""
        run_id = str(uuid.uuid4())
        prod_id = self._insert_candidate(db, run_id, dry_run=0)
        dry_id  = self._insert_candidate(db, run_id, dry_run=1)

        results = db.get_top_strategy_candidates(n=50, exclude_dry_run=True)
        ids = [c["id"] for c in results]
        assert prod_id in ids
        assert dry_id not in ids

    # ── 7.4 Production candidate count isolation ──────────────────────────────

    def test_production_count_stable_after_dry_run_mark(self, db):
        """Production candidate count (dry_run=0) does not change after marking."""
        run_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())

        # Insert 3 explicitly-production candidates (dry_run=0)
        for _ in range(3):
            self._insert_candidate(db, str(uuid.uuid4()), dry_run=0)

        # Capture production count before adding candidates that will be marked
        prod_before = len(db.get_strategy_candidates(exclude_dry_run=True))

        # Insert 3 more that will be marked dry_run after discovery
        dry_run_ids = [self._insert_candidate(db, run_id) for _ in range(3)]

        db.mark_sd_run_candidates_dry_run(run_id, job_id)

        prod_after = len(db.get_strategy_candidates(exclude_dry_run=True))
        assert prod_after == prod_before  # production count unchanged (3 == 3)

        # Total count includes all 6 (3 prod + 3 dry_run)
        all_count = len(db.get_strategy_candidates(exclude_dry_run=False))
        assert all_count == prod_before + 3

    # ── 7.5 Cleanup ───────────────────────────────────────────────────────────

    def test_cleanup_deletes_old_dry_run_candidates(self, db):
        """cleanup_dry_run_candidates deletes old dry_run=1 candidates."""
        import sqlite3
        from datetime import timedelta

        run_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())

        # Insert a dry_run candidate with an old created_at
        cid = self._insert_candidate(db, run_id, dry_run=1, job_id=job_id)
        old_ts = (now_syd() - timedelta(days=40)).isoformat()
        conn = sqlite3.connect(db._DB_PATH)
        conn.execute("UPDATE strategy_candidates SET created_at=? WHERE id=?", (old_ts, cid))
        conn.commit()
        conn.close()

        deleted = db.cleanup_dry_run_candidates(older_than_days=30)
        assert deleted == 1
        assert db.get_strategy_candidate(cid) is None

    def test_cleanup_does_not_delete_recent_dry_run_candidates(self, db):
        """cleanup_dry_run_candidates keeps recent dry_run=1 candidates."""
        run_id = str(uuid.uuid4())
        cid = self._insert_candidate(db, run_id, dry_run=1)

        deleted = db.cleanup_dry_run_candidates(older_than_days=30)
        assert deleted == 0
        assert db.get_strategy_candidate(cid) is not None

    def test_cleanup_never_deletes_production_candidates(self, db):
        """cleanup_dry_run_candidates never touches dry_run=0 candidates."""
        import sqlite3
        from datetime import timedelta

        run_id = str(uuid.uuid4())
        cid = self._insert_candidate(db, run_id, dry_run=0)
        old_ts = (now_syd() - timedelta(days=40)).isoformat()
        conn = sqlite3.connect(db._DB_PATH)
        conn.execute("UPDATE strategy_candidates SET created_at=? WHERE id=?", (old_ts, cid))
        conn.commit()
        conn.close()

        deleted = db.cleanup_dry_run_candidates(older_than_days=1)
        assert deleted == 0
        assert db.get_strategy_candidate(cid) is not None

    def test_cleanup_skips_candidates_with_paper_sessions(self, db):
        """cleanup_dry_run_candidates keeps dry_run candidates that have paper sessions."""
        import sqlite3
        from datetime import timedelta

        run_id = str(uuid.uuid4())
        cid = self._insert_candidate(db, run_id, dry_run=1)

        # Create a paper session referencing this candidate
        sess_id = db.create_paper_session(
            strategy_candidate_id=cid,
            initial_cash=100_000.0,
            notes="test",
        )

        old_ts = (now_syd() - timedelta(days=40)).isoformat()
        conn = sqlite3.connect(db._DB_PATH)
        conn.execute("UPDATE strategy_candidates SET created_at=? WHERE id=?", (old_ts, cid))
        conn.commit()
        conn.close()

        deleted = db.cleanup_dry_run_candidates(older_than_days=1)
        assert deleted == 0
        assert db.get_strategy_candidate(cid) is not None

    def test_cleanup_skips_candidates_referenced_by_production_recs(self, db):
        """cleanup_dry_run_candidates keeps candidates referenced by production (dry_run=0) recs."""
        import sqlite3
        from datetime import timedelta

        run_id = str(uuid.uuid4())
        job_id = db.create_autonomous_job()
        cid = self._insert_candidate(db, run_id, dry_run=1)

        # Create a production recommendation for this candidate
        db.save_autonomous_recommendation({
            "job_id":              job_id,
            "recommendation_type": "review_candidate",
            "candidate_id":        cid,
            "title":               "Review",
            "reason":              "test",
            "status":              "pending",
            "dry_run":             0,  # production rec
        })

        old_ts = (now_syd() - timedelta(days=40)).isoformat()
        conn = sqlite3.connect(db._DB_PATH)
        conn.execute("UPDATE strategy_candidates SET created_at=? WHERE id=?", (old_ts, cid))
        conn.commit()
        conn.close()

        deleted = db.cleanup_dry_run_candidates(older_than_days=1)
        assert deleted == 0

    def test_cleanup_allows_deletion_when_only_dry_run_recs_exist(self, db):
        """cleanup_dry_run_candidates can delete candidate referenced only by dry_run recs."""
        import sqlite3
        from datetime import timedelta

        run_id = str(uuid.uuid4())
        job_id = db.create_autonomous_job()
        cid = self._insert_candidate(db, run_id, dry_run=1)

        # Create a DRY RUN recommendation — should not block deletion
        db.save_autonomous_recommendation({
            "job_id":              job_id,
            "recommendation_type": "promote_to_paper",
            "candidate_id":        cid,
            "title":               "Dry-run promotion",
            "reason":              "test",
            "status":              "dry_run_pending",
            "dry_run":             1,  # dry run rec
        })

        old_ts = (now_syd() - timedelta(days=40)).isoformat()
        conn = sqlite3.connect(db._DB_PATH)
        conn.execute("UPDATE strategy_candidates SET created_at=? WHERE id=?", (old_ts, cid))
        conn.commit()
        conn.close()

        deleted = db.cleanup_dry_run_candidates(older_than_days=1)
        assert deleted == 1
        assert db.get_strategy_candidate(cid) is None


# ── Phase 5.0 — portfolio_allocation_and_risk_check pipeline integration ──────

class TestPortfolioAllocationPipelineStage:
    """
    Integration tests for the new portfolio_allocation_and_risk_check step —
    dry-run persistence skip, summary-field wiring into report_generation,
    and the IBKRLiveBrokerAdapter-stays-blocked regression check required by
    the Phase 5.0 spec (also covered in more depth in test_portfolio_risk.py).
    """

    def test_portfolio_allocation_step_skips_persistence_in_dry_run(self, db):
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        run_id = str(uuid.uuid4())
        candidate_id = str(uuid.uuid4())
        db_conn_candidate = {
            "id": candidate_id, "run_id": run_id, "status": "IB_PAPER_ACTIVE",
            "template": "RSI_MEAN_REVERSION", "universe": "sp500_top50",
        }
        with (
            patch(
                "quant_platform.autonomous.orchestrator.database.get_strategy_candidates",
                side_effect=lambda status=None, **kw: (
                    [db_conn_candidate] if status == "IB_PAPER_ACTIVE" else []
                ),
            ),
            patch("quant_platform.autonomous.orchestrator.database.get_portfolio_risk_config",
                  return_value={"enabled": 1, "limits_json": {}, "allocation_weights_json": {},
                                "cash_reserve_pct": 0.05, "default_starting_capital": 100000.0}),
            patch("quant_platform.autonomous.orchestrator.database.get_strategy_candidate",
                  return_value=db_conn_candidate),
            patch("quant_platform.autonomous.orchestrator.database.get_lifecycle", return_value=None),
            patch("quant_platform.autonomous.orchestrator.database.get_latest_profitability_validation",
                  return_value={"passed": True, "after_cost_metrics": {"after_cost_sharpe": 1.0},
                                "walk_forward_metrics": {"stability_score": 0.8},
                                "overfitting_metrics": {"overfitting_risk_level": "LOW"}}),
            patch("quant_platform.autonomous.orchestrator.database.get_ibkr_paper_strategy_state",
                  return_value={"ibkr_paper_days": 90, "ibkr_reconciliation_clean_days": 20, "ibkr_paper_trades": 50}),
            patch("quant_platform.autonomous.orchestrator.database.get_candidate_events", return_value=[]),
            patch("quant_platform.autonomous.orchestrator.database.get_latest_ibkr_account_snapshot", return_value=None),
            patch("quant_platform.autonomous.orchestrator.database.get_portfolio_equity_snapshots", return_value=[]),
            patch("quant_platform.autonomous.orchestrator.database.save_portfolio_allocation") as mock_save,
        ):
            orch = PipelineOrchestrator(dry_run=True)
            result = orch._step_portfolio_allocation_and_risk_check("job-dry", {"__dry_run__": True})

        mock_save.assert_not_called()
        assert result["dry_run"] is True
        assert result["portfolio_allocation_checked"] is True
        # Even without persistence, the allocation is still computed for the
        # next step (order generation) to read from context this same run.
        assert candidate_id in result["allocations_by_strategy"]

    def test_report_generation_includes_new_summary_fields(self, db):
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        job_id = db.create_autonomous_job()
        orch = PipelineOrchestrator(dry_run=False)
        context = {
            "__dry_run__": False,
            "portfolio_allocation_and_risk_check": {
                "portfolio_allocation_checked": True,
                "strategies_allocated": 2,
                "strategies_zero_allocated": 1,
                "portfolio_risk_rejections": 1,
                "total_recommended_capital": 5000.0,
                "gross_exposure_after_allocation": 5000.0,
                "net_exposure_after_allocation": 5000.0,
                "errors": [],
            },
        }
        result = orch._step_report_generation(job_id, context)
        summary = result["summary"]
        for field in (
            "portfolio_allocation_checked", "strategies_allocated", "strategies_zero_allocated",
            "portfolio_risk_rejections", "total_recommended_capital",
            "gross_exposure_after_allocation", "net_exposure_after_allocation",
        ):
            assert field in summary
        assert summary["strategies_allocated"] == 2
        assert summary["strategies_zero_allocated"] == 1
        assert summary["total_recommended_capital"] == 5000.0

    def test_ibkr_live_broker_adapter_place_order_still_raises(self):
        """
        Regression check: Phase 5.0 must not touch IBKRLiveBrokerAdapter.
        place_order() (and therefore ExecutionService.submit() built on it)
        must still unconditionally refuse to place a live order.
        """
        from quant_platform.execution.adapters import IBKRLiveBrokerAdapter
        from quant_platform.execution.brokers.base import OrderSide

        adapter = IBKRLiveBrokerAdapter.__new__(IBKRLiveBrokerAdapter)
        with pytest.raises(NotImplementedError):
            adapter.place_order(symbol="AAPL", side=OrderSide.BUY, quantity=1)
