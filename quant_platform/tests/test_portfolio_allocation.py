"""Tests for the Phase 5.0 portfolio capital allocator."""
from __future__ import annotations

import sqlite3
import sys
import uuid
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.core import database
from quant_platform.portfolio_risk.allocator import (
    DEFAULT_ALLOCATION_WEIGHTS,
    compute_allocations,
    score_strategy,
)
from quant_platform.portfolio_risk.risk_limits import PortfolioRiskLimits
from quant_platform.execution import ibkr_paper_pipeline
from quant_platform.strategy_discovery.definitions import StrategyStatus


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "test_portfolio_allocation.db"
    database.init(str(db_path))
    yield database


def _insert_candidate(db, status: str = "IB_PAPER_ACTIVE", universe: str = "sp500_top50") -> str:
    cid = str(uuid.uuid4())
    conn = sqlite3.connect(db._DB_PATH)
    conn.execute(
        """INSERT INTO strategy_candidates
           (id, run_id, name, universe, factors, rules, template, status,
            filter_passed, dry_run, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
        (cid, str(uuid.uuid4()), "Strat", universe, "[]", "{}", "RSI_MEAN_REVERSION", status, 1, 0),
    )
    conn.commit()
    conn.close()
    return cid


def _passing_profitability(**overrides) -> dict:
    base = {
        "after_cost_sharpe": 1.5,
        "net_return_after_costs": 0.10,
        "after_cost_max_drawdown": 0.08,
        "trade_count": 50,
    }
    base.update(overrides)
    return {
        "passed": True,
        "after_cost_metrics": {
            "after_cost_sharpe": base["after_cost_sharpe"],
            "net_return_after_costs": base["net_return_after_costs"],
            "after_cost_max_drawdown": base["after_cost_max_drawdown"],
            "trade_count": base["trade_count"],
        },
        "walk_forward_metrics": {"stability_score": overrides.get("stability_score", 0.85)},
        "overfitting_metrics": {"overfitting_risk_level": overrides.get("overfitting_risk_level", "LOW")},
    }


def _save_profitability(db, strategy_id: str, profitability: dict, trading_date: str = "2026-07-01") -> None:
    db.save_profitability_validation({
        "strategy_id": strategy_id, "trading_date": trading_date,
        "source_data_type": "IBKR_PAPER", "passed": profitability["passed"], "fail_reasons": [],
        "gross_metrics": {}, "after_cost_metrics": profitability["after_cost_metrics"],
        "walk_forward_metrics": profitability["walk_forward_metrics"],
        "overfitting_metrics": profitability["overfitting_metrics"],
    })


def _mature_ibkr_state(**overrides) -> dict:
    base = {"ibkr_paper_days": 90, "ibkr_reconciliation_clean_days": 20, "ibkr_paper_trades": 50}
    base.update(overrides)
    return base


class TestScoreStrategyHardZeroGates:
    """score_strategy() is a pure function — no DB needed for these."""

    def test_missing_profitability_validation_zeroes_allocation(self):
        score, reasons, flags, hard_zero, reason = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle=None, profitability=None,
            ibkr_state=_mature_ibkr_state(), recent_events=[], now=datetime.utcnow(),
        )
        assert hard_zero is True
        assert reason == "no_profitability_validation"

    def test_failed_profitability_validation_zeroes_allocation(self):
        profitability = _passing_profitability()
        profitability["passed"] = False
        score, reasons, flags, hard_zero, reason = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle=None, profitability=profitability,
            ibkr_state=_mature_ibkr_state(), recent_events=[], now=datetime.utcnow(),
        )
        assert hard_zero is True
        assert reason == "failed_profitability_validation"

    @pytest.mark.parametrize("state", ["watchlist", "degraded", "paused", "retired", "archived"])
    def test_lifecycle_state_zeroes_allocation(self, state):
        score, reasons, flags, hard_zero, reason = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle={"status": state},
            profitability=_passing_profitability(), ibkr_state=_mature_ibkr_state(),
            recent_events=[], now=datetime.utcnow(),
        )
        assert hard_zero is True
        assert reason == f"lifecycle_state={state}"

    @pytest.mark.parametrize("status", [
        StrategyStatus.IB_PAPER_DEGRADED.value, StrategyStatus.IB_PAPER_PAUSED.value,
    ])
    def test_ib_paper_degraded_or_paused_status_zeroes_allocation(self, status):
        score, reasons, flags, hard_zero, reason = score_strategy(
            {"id": "s1", "status": status}, lifecycle=None, profitability=_passing_profitability(),
            ibkr_state=_mature_ibkr_state(), recent_events=[], now=datetime.utcnow(),
        )
        assert hard_zero is True
        assert reason == f"strategy_status={status}"

    def test_extreme_overfitting_zeroes_allocation_defensively(self):
        profitability = _passing_profitability(overfitting_risk_level="EXTREME")
        score, reasons, flags, hard_zero, reason = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle=None, profitability=profitability,
            ibkr_state=_mature_ibkr_state(), recent_events=[], now=datetime.utcnow(),
        )
        assert hard_zero is True
        assert reason == "overfitting_extreme"

    def test_profitable_strategy_no_hard_zero_positive_score(self):
        score, reasons, flags, hard_zero, reason = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle={"status": "shadow"},
            profitability=_passing_profitability(), ibkr_state=_mature_ibkr_state(),
            recent_events=[], now=datetime.utcnow(),
        )
        assert hard_zero is False
        assert score > 0


class TestScoreStrategyGraduatedMultipliers:
    def test_high_overfitting_reduces_score_vs_low(self):
        low_score, *_ = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle=None,
            profitability=_passing_profitability(overfitting_risk_level="LOW"),
            ibkr_state=_mature_ibkr_state(), recent_events=[], now=datetime.utcnow(),
        )
        high_score, *_ = score_strategy(
            {"id": "s1", "status": "IB_PAPER_ACTIVE"}, lifecycle=None,
            profitability=_passing_profitability(overfitting_risk_level="HIGH"),
            ibkr_state=_mature_ibkr_state(), recent_events=[], now=datetime.utcnow(),
        )
        assert 0 < high_score < low_score

    def test_medium_overfitting_between_low_and_high(self):
        low_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(overfitting_risk_level="LOW"),
            _mature_ibkr_state(), [], datetime.utcnow(),
        )
        med_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(overfitting_risk_level="MEDIUM"),
            _mature_ibkr_state(), [], datetime.utcnow(),
        )
        high_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(overfitting_risk_level="HIGH"),
            _mature_ibkr_state(), [], datetime.utcnow(),
        )
        assert high_score < med_score < low_score

    def test_new_strategy_age_ramp_reduces_score_but_nonzero(self):
        mature_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(), _mature_ibkr_state(ibkr_paper_days=90),
            [], datetime.utcnow(),
        )
        new_score, _, flags, hard_zero, _ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(), _mature_ibkr_state(ibkr_paper_days=1),
            [], datetime.utcnow(),
        )
        assert hard_zero is False
        assert 0 < new_score < mature_score
        assert "NEW_STRATEGY" in flags

    def test_low_trade_count_reduces_confidence_multiplier(self):
        many_trades_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(trade_count=100),
            _mature_ibkr_state(ibkr_paper_trades=100), [], datetime.utcnow(),
        )
        few_trades_score, _, flags, _, _ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(trade_count=2),
            _mature_ibkr_state(ibkr_paper_trades=2), [], datetime.utcnow(),
        )
        assert few_trades_score < many_trades_score
        assert "LOW_TRADE_COUNT" in flags

    def test_recent_degradation_event_penalizes_score(self):
        clean_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(), _mature_ibkr_state(), [], datetime.utcnow(),
        )
        recent_events = [{
            "event_type": "PROFITABILITY_VALIDATION_FAILED",
            "created_at": datetime.utcnow().isoformat(),
        }]
        penalized_score, _, flags, _, _ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(), _mature_ibkr_state(),
            recent_events, datetime.utcnow(),
        )
        assert penalized_score < clean_score
        assert "RECENT_DEGRADATION_EVENT" in flags

    def test_no_reconciliation_history_flagged_and_reduces_score(self):
        with_history_score, *_ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(),
            _mature_ibkr_state(ibkr_reconciliation_clean_days=20), [], datetime.utcnow(),
        )
        no_history_score, _, flags, _, _ = score_strategy(
            {"id": "s1"}, None, _passing_profitability(),
            _mature_ibkr_state(ibkr_reconciliation_clean_days=0), [], datetime.utcnow(),
        )
        assert no_history_score < with_history_score
        assert "NO_RECONCILIATION_HISTORY" in flags


class TestComputeAllocations:
    def test_profitable_strategy_receives_positive_allocation(self, db):
        cid = _insert_candidate(db)
        _save_profitability(db, cid, _passing_profitability())
        db.upsert_ibkr_paper_strategy_state(cid, **_mature_ibkr_state())

        results = compute_allocations([cid], 100_000, PortfolioRiskLimits(), "2026-07-02")
        assert len(results) == 1
        r = results[0]
        assert r.hard_zero is False
        assert r.recommended_capital > 0
        assert r.max_position_notional > 0
        assert r.max_daily_order_notional > 0

    def test_failed_profitability_validation_receives_zero_allocation(self, db):
        cid = _insert_candidate(db)
        bad = _passing_profitability()
        bad["passed"] = False
        _save_profitability(db, cid, bad)

        results = compute_allocations([cid], 100_000, PortfolioRiskLimits(), "2026-07-02")
        assert results[0].hard_zero is True
        assert results[0].recommended_capital == 0.0

    def test_watchlist_strategy_receives_zero_allocation(self, db):
        cid = _insert_candidate(db)
        _save_profitability(db, cid, _passing_profitability())
        db.upsert_lifecycle(cid, "watchlist")

        results = compute_allocations([cid], 100_000, PortfolioRiskLimits(), "2026-07-02")
        assert results[0].hard_zero is True
        assert results[0].recommended_capital == 0.0

    def test_weight_normalization_does_not_exceed_allocatable_capital(self, db):
        cids = [_insert_candidate(db) for _ in range(4)]
        for cid in cids:
            _save_profitability(db, cid, _passing_profitability())
            db.upsert_ibkr_paper_strategy_state(cid, **_mature_ibkr_state())

        total_allocatable = 100_000
        results = compute_allocations(cids, total_allocatable, PortfolioRiskLimits(), "2026-07-02")
        total_recommended = sum(r.recommended_capital for r in results)
        assert total_recommended <= total_allocatable * PortfolioRiskLimits().max_total_gross_exposure_pct + 1e-6

    def test_per_strategy_cap_clamps_dominant_strategy(self, db):
        # One strategy far outscoring three weak ones should still be capped
        # at max_exposure_per_strategy_pct of allocatable capital.
        strong_cid = _insert_candidate(db)
        _save_profitability(db, strong_cid, _passing_profitability(
            after_cost_sharpe=5.0, net_return_after_costs=0.5, stability_score=1.0,
        ))
        db.upsert_ibkr_paper_strategy_state(strong_cid, **_mature_ibkr_state())

        weak_cids = [_insert_candidate(db) for _ in range(3)]
        for cid in weak_cids:
            _save_profitability(db, cid, _passing_profitability(
                after_cost_sharpe=0.1, net_return_after_costs=0.001, stability_score=0.05,
            ))
            db.upsert_ibkr_paper_strategy_state(cid, **_mature_ibkr_state())

        limits = PortfolioRiskLimits(max_exposure_per_strategy_pct=0.25)
        results = compute_allocations(
            [strong_cid] + weak_cids, 100_000, limits, "2026-07-02",
        )
        strong_result = next(r for r in results if r.strategy_id == strong_cid)
        assert strong_result.recommended_weight <= limits.max_exposure_per_strategy_pct + 1e-6

    def test_zero_strategies_returns_empty_list(self):
        assert compute_allocations([], 100_000, PortfolioRiskLimits(), "2026-07-02") == []


class TestGenerateDecisionsAllocationIntegration:
    def test_generate_decisions_falls_back_without_allocation(self, db, monkeypatch):
        """allocation=None must preserve pre-Phase-5.0 behavior exactly."""
        candidate = {"id": str(uuid.uuid4()), "status": "IB_PAPER_ACTIVE", "universe": "sp500_top50"}
        monkeypatch.setattr(database, "get_lifecycle", lambda sid: {"status": "shadow"})

        adapter = object.__new__(ibkr_paper_pipeline.IBKRPaperBrokerAdapter)
        # Signals empty -> generate_decisions should return [] without needing
        # a real adapter/account (no BUY/SELL branch reached).
        monkeypatch.setattr(ibkr_paper_pipeline, "kill_switch_active", lambda: False)
        monkeypatch.setattr(ibkr_paper_pipeline, "_is_market_hours", lambda cfg=None: True)
        monkeypatch.setattr(adapter, "health", lambda: {"authenticated": True}, raising=False)
        monkeypatch.setattr(adapter, "get_position", lambda sym: None, raising=False)
        monkeypatch.setattr(
            ibkr_paper_pipeline, "evaluate_signals",
            lambda cand, positions: ([], {}, "2026-07-02", []),
        )

        decisions = ibkr_paper_pipeline.generate_decisions(candidate, adapter, trading_date="2026-07-02")
        assert decisions == []

    def test_generate_decisions_zero_allocation_short_circuits(self, db, monkeypatch):
        candidate = {"id": str(uuid.uuid4()), "status": "IB_PAPER_ACTIVE", "universe": "sp500_top50"}
        monkeypatch.setattr(database, "get_lifecycle", lambda sid: {"status": "shadow"})
        allocation = {"hard_zero": True, "hard_zero_reason": "failed_profitability_validation", "recommended_capital": 0.0}

        adapter = object.__new__(ibkr_paper_pipeline.IBKRPaperBrokerAdapter)
        decisions = ibkr_paper_pipeline.generate_decisions(
            candidate, adapter, trading_date="2026-07-02", allocation=allocation,
        )
        assert len(decisions) == 1
        assert decisions[0]["status"] == "rejected_zero_allocation"
        assert decisions[0]["reason"] == "failed_profitability_validation"
