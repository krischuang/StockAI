"""Tests for the full autonomous strategy lifecycle extension (Phase 4.7).

Covers the new pipeline stages added on top of the Phase 4 8-step pipeline:
  paper_performance_gate, shadow_session_creation, shadow_trading_step,
  live_readiness_evaluation, lifecycle_transition.

Safety invariants exercised here:
  - No real order is ever placed (IBKRLiveBrokerAdapter stays blocked)
  - dry_run never creates real paper/shadow sessions or DB side effects
  - Repeated same-day runs never create duplicate recommendations/events
"""
from __future__ import annotations

import sys
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Stub yfinance so nothing here ever touches the network
import pandas as pd
import numpy as np

_YF_STUB: MagicMock = MagicMock()
_YF_STUB.download.return_value = pd.DataFrame()
sys.modules.setdefault("yfinance", _YF_STUB)

from quant_platform.core import database
from quant_platform.core.timeutils import now_syd
from quant_platform.autonomous import orchestrator as orchestrator_mod
from quant_platform.autonomous.orchestrator import PipelineOrchestrator, PIPELINE_STEPS
from quant_platform.execution.adapters import IBKRLiveBrokerAdapter
from quant_platform.execution.brokers.base import OrderSide, OrderType
from quant_platform.governance.lifecycle_manager import AutonomousLifecycleManager, StrategyLifecycleState
from quant_platform.analytics.after_cost_performance import AfterCostResult, SOURCE_SHADOW
from quant_platform.validation.walk_forward import WalkForwardResult
from quant_platform.validation.overfitting import OverfittingResult, RISK_LOW


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "test_lifecycle.db"
    database.init(str(db_path))
    yield database


def _insert_candidate(
    db,
    *,
    name: str = "Strat",
    universe: str = "FAANG",
    train_sharpe: float = 1.2,
    oos_sharpe: float = 0.9,
    dry_run: int = 0,
    n_equity_points: int = 260,
    run_id: str | None = None,
    factors: str = "[]",
    rules: str = "{}",
    template: str = "test_template",
    ranking_score: float = 1.0,
) -> str:
    import json
    import sqlite3

    cid = str(uuid.uuid4())
    conn = sqlite3.connect(db._DB_PATH)
    equity_curve = [{"date": f"2024-01-{i%28+1:02d}", "value": 100_000 + i * 10} for i in range(n_equity_points)]
    conn.execute(
        """INSERT INTO strategy_candidates
           (id, run_id, name, universe, factors, rules, template, status,
            filter_passed, dry_run, train_metrics, oos_metrics, equity_curve,
            max_drawdown, created_at, ranking_score)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?)""",
        (
            cid, run_id or str(uuid.uuid4()), name, universe, factors, rules, template,
            "PASSED_BACKTEST", 1, dry_run,
            json.dumps({"sharpe": train_sharpe}),
            json.dumps({"sharpe": oos_sharpe}),
            json.dumps(equity_curve),
            -0.08,
            ranking_score,
        ),
    )
    conn.commit()
    conn.close()
    return cid


def _make_active_paper_session(
    db,
    candidate_id: str,
    *,
    days: int = 35,
    trades: int = 15,
    sharpe: float = 0.8,
    total_return: float = 0.05,
    max_drawdown: float = -0.05,
    degradation: str = "OK",
    last_error: str = "",
) -> dict:
    session = db.create_paper_session(strategy_candidate_id=candidate_id, initial_cash=100_000.0)
    started_at = (now_syd() - timedelta(days=days)).isoformat()
    db.update_paper_session(session["id"], {
        "status": "ACTIVE",
        "started_at": started_at,
        "total_trades": trades,
        "sharpe": sharpe,
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "degradation": degradation,
        "last_error": last_error,
    })
    return db.get_paper_session(session["id"])


def _promote_to_shadow(db, cid: str) -> str:
    session_id = str(uuid.uuid4())
    db.create_shadow_session(
        session_id=session_id, strategy_id=cid, strategy_name="Strat",
        universe=["AAPL"], starting_capital=100_000.0,
    )
    for i in range(25):
        db.save_shadow_pnl_snapshot(session_id, {
            "date": f"2024-02-{i % 28 + 1:02d}", "equity": 100_000 + i * 50,
            "cash": 50_000, "num_positions": 1, "realised_pnl": 10, "unrealised_pnl": 5,
            "total_pnl": 15, "trades_today": 1,
        })
    return session_id


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pipeline stage order
# ─────────────────────────────────────────────────────────────────────────────

class TestPipelineStageOrder:
    def test_pipeline_includes_all_22_stages_in_order(self):
        expected = [
            "scanner", "strategy_discovery", "candidate_selection", "suspicion_scoring",
            "paper_session_creation", "paper_trading_step", "paper_performance_gate",
            "shadow_session_creation", "shadow_trading_step", "shadow_decay_check",
            "ibkr_paper_eligibility_check", "portfolio_allocation_and_risk_check",
            "ibkr_paper_order_generation",
            "ibkr_paper_order_submission", "ibkr_paper_sync",
            "ibkr_reconciliation", "ibkr_paper_performance_gate",
            "profitability_validation",
            "live_readiness_evaluation", "lifecycle_transition", "decay_check", "report_generation",
        ]
        assert PIPELINE_STEPS == expected

    def test_new_stages_come_after_paper_trading_and_before_decay_check(self):
        idx = {s: i for i, s in enumerate(PIPELINE_STEPS)}
        assert idx["paper_trading_step"] < idx["paper_performance_gate"]
        assert idx["paper_performance_gate"] < idx["shadow_session_creation"]
        assert idx["shadow_session_creation"] < idx["shadow_trading_step"]
        assert idx["shadow_trading_step"] < idx["shadow_decay_check"]
        assert idx["shadow_decay_check"] < idx["ibkr_paper_eligibility_check"]
        assert idx["ibkr_paper_performance_gate"] < idx["profitability_validation"]
        assert idx["profitability_validation"] < idx["live_readiness_evaluation"]
        assert idx["live_readiness_evaluation"] < idx["lifecycle_transition"]
        assert idx["lifecycle_transition"] < idx["decay_check"]
        assert idx["decay_check"] < idx["report_generation"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Paper performance gate
# ─────────────────────────────────────────────────────────────────────────────

class TestPaperPerformanceGate:
    def test_gate_passes_qualifying_session(self, db):
        cid = _insert_candidate(db)
        _make_active_paper_session(db, cid, days=35, trades=15, sharpe=0.8, total_return=0.05, max_drawdown=-0.05)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_paper_performance_gate("job-1", {"__dry_run__": False})

        assert result["passed"] == 1
        assert result["failed"] == 0
        assert cid in result["passed_ids"]

        events = db.get_candidate_events(cid)
        assert any(e["event_type"] == "PAPER_GATE_PASSED" for e in events)

        recs = db.get_autonomous_recommendations(limit=50)
        assert any(r["recommendation_type"] == "promote_to_shadow" and r["candidate_id"] == cid for r in recs)

    def test_gate_rejects_with_reasons_when_thresholds_fail(self, db):
        cid = _insert_candidate(db)
        # Too few days, too few trades, negative sharpe
        _make_active_paper_session(db, cid, days=3, trades=1, sharpe=-0.2, total_return=-0.01, max_drawdown=-0.02)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_paper_performance_gate("job-1", {"__dry_run__": False})

        assert result["failed"] == 1
        assert result["passed"] == 0
        assert cid in result["failed_ids"]

        events = db.get_candidate_events(cid)
        failed_events = [e for e in events if e["event_type"] == "PAPER_GATE_FAILED"]
        assert len(failed_events) == 1
        assert "paper_days" in failed_events[0]["reason"] or failed_events[0]["reason"]

    def test_degraded_session_does_not_pass_gate(self, db):
        """A session flagged DEGRADED must never pass the paper gate, regardless of Sharpe."""
        cid = _insert_candidate(db)
        _make_active_paper_session(
            db, cid, days=40, trades=20, sharpe=1.5, total_return=0.10,
            max_drawdown=-0.05, degradation="DEGRADED",
        )

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_paper_performance_gate("job-1", {"__dry_run__": False})

        assert cid in result["failed_ids"]
        assert cid not in result["passed_ids"]

    def test_gate_is_idempotent_across_same_day_runs(self, db):
        cid = _insert_candidate(db)
        _make_active_paper_session(db, cid, days=35, trades=15, sharpe=0.8, total_return=0.05, max_drawdown=-0.05)

        orch = PipelineOrchestrator(dry_run=False)
        orch._step_paper_performance_gate("job-1", {"__dry_run__": False})
        # Second run, same day, different job id
        result2 = orch._step_paper_performance_gate("job-2", {"__dry_run__": False})

        # No new evaluation should happen — already gated today
        assert result2["evaluated"] == 0

        events = [e for e in db.get_candidate_events(cid) if e["event_type"] == "PAPER_GATE_PASSED"]
        recs = [r for r in db.get_autonomous_recommendations(limit=50)
                if r["recommendation_type"] == "promote_to_shadow" and r["candidate_id"] == cid]
        assert len(events) == 1
        assert len(recs) == 1

    def test_dry_run_gate_does_not_persist_events(self, db):
        cid = _insert_candidate(db)
        _make_active_paper_session(db, cid, days=35, trades=15, sharpe=0.8, total_return=0.05, max_drawdown=-0.05)

        orch = PipelineOrchestrator(dry_run=True)
        result = orch._step_paper_performance_gate("job-1", {"__dry_run__": True})

        assert result["dry_run"] is True
        assert cid in result["passed_ids"]
        assert len(result["would_pass"]) == 1
        assert db.get_candidate_events(cid) == []


# ─────────────────────────────────────────────────────────────────────────────
# 3. Shadow session creation
# ─────────────────────────────────────────────────────────────────────────────

class TestShadowSessionCreation:
    def test_creates_shadow_session_for_gate_passed_candidate(self, db):
        cid = _insert_candidate(db)
        orch = PipelineOrchestrator(dry_run=False)
        context = {"__dry_run__": False, "paper_performance_gate": {"passed_ids": [cid]}}

        result = orch._step_shadow_session_creation("job-1", context)

        assert result["sessions_created"] == 1
        sessions = db.get_shadow_sessions_for_strategy(cid)
        assert len(sessions) == 1
        events = db.get_candidate_events(cid)
        assert any(e["event_type"] == "PROMOTED_TO_SHADOW" for e in events)

    def test_shadow_session_creation_is_idempotent(self, db):
        cid = _insert_candidate(db)
        orch = PipelineOrchestrator(dry_run=False)
        context = {"__dry_run__": False, "paper_performance_gate": {"passed_ids": [cid]}}

        orch._step_shadow_session_creation("job-1", context)
        result2 = orch._step_shadow_session_creation("job-2", context)

        assert result2["sessions_created"] == 0
        assert result2["skipped"] == 1
        sessions = db.get_shadow_sessions_for_strategy(cid, status="active")
        assert len(sessions) == 1

    def test_dry_run_does_not_create_shadow_session(self, db):
        cid = _insert_candidate(db)
        orch = PipelineOrchestrator(dry_run=True)
        context = {"__dry_run__": True, "paper_performance_gate": {"passed_ids": [cid]}}

        result = orch._step_shadow_session_creation("job-1", context)

        assert result["sessions_created"] == 0
        assert db.get_shadow_sessions_for_strategy(cid) == []

    def test_dry_run_candidate_never_promoted_even_in_live_mode(self, db):
        cid = _insert_candidate(db, dry_run=1)
        orch = PipelineOrchestrator(dry_run=False)
        context = {"__dry_run__": False, "paper_performance_gate": {"passed_ids": [cid]}}

        result = orch._step_shadow_session_creation("job-1", context)

        assert result["sessions_created"] == 0
        assert db.get_shadow_sessions_for_strategy(cid) == []


# ─────────────────────────────────────────────────────────────────────────────
# 4. Live readiness evaluation
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveReadinessEvaluation:
    def _promote_to_shadow(self, db, cid: str) -> str:
        session_id = str(uuid.uuid4())
        db.create_shadow_session(
            session_id=session_id, strategy_id=cid, strategy_name="Strat",
            universe=["AAPL"], starting_capital=100_000.0,
        )
        # A couple of PnL snapshots so shadow_days > 0
        for i in range(25):
            db.save_shadow_pnl_snapshot(session_id, {
                "date": f"2024-02-{i % 28 + 1:02d}", "equity": 100_000 + i * 50,
                "cash": 50_000, "num_positions": 1, "realised_pnl": 10, "unrealised_pnl": 5,
                "total_pnl": 15, "trades_today": 1,
            })
        return session_id

    def test_marks_strategy_live_ready_without_submitting_orders(self, db, monkeypatch):
        cid = _insert_candidate(db, train_sharpe=1.5, oos_sharpe=1.2, n_equity_points=300)
        self._promote_to_shadow(db, cid)

        # Phase 4.9: live_readiness_evaluation now also requires a passing
        # profitability_validations row (see the guard clause it added) —
        # this test is about the readiness pipeline itself, so seed a pass.
        db.save_profitability_validation({
            "strategy_id": cid, "trading_date": "2024-03-01", "source_data_type": "SHADOW",
            "passed": True, "fail_reasons": [],
            "gross_metrics": {}, "after_cost_metrics": {}, "walk_forward_metrics": {}, "overfitting_metrics": {},
        })

        # Make every automated stage pass except operator sign-off (which never auto-passes)
        monkeypatch.setattr(database, "count_recent_safety_violations", lambda hours=24: 0)
        monkeypatch.setattr(database, "count_critical_reconciliation_mismatches", lambda: 0)

        orch = PipelineOrchestrator(dry_run=False)
        # Loosen thresholds that this minimal fixture can't realistically satisfy
        from quant_platform.execution import readiness as readiness_mod
        monkeypatch.setattr(
            readiness_mod.LiveReadinessPipeline, "__init__",
            lambda self, thresholds=None: setattr(
                self, "thresh",
                readiness_mod.ReadinessThresholds(
                    min_backtest_days=100, min_paper_days=0, min_shadow_days=10,
                    require_monte_carlo=False, require_alpha_tracking=False,
                    min_paper_runner_days=0,
                ),
            ),
        )

        result = orch._step_live_readiness_evaluation("job-1", {"__dry_run__": False})

        assert result["approved"] == 1
        assert cid in result["approved_ids"]

        candidate = db.get_strategy_candidate(cid)
        assert candidate["status"] == "LIVE_READY"

        recs = db.get_autonomous_recommendations(limit=50)
        assert any(
            r["recommendation_type"] == "operator_live_signoff_required" and r["candidate_id"] == cid
            for r in recs
        )
        # No live order was ever placed — the live broker adapter must stay untouched
        with pytest.raises(NotImplementedError):
            IBKRLiveBrokerAdapter()._broker()

    def test_unresolved_safety_violation_blocks_live_ready(self, db, monkeypatch):
        cid = _insert_candidate(db, train_sharpe=1.5, oos_sharpe=1.2, n_equity_points=300)
        self._promote_to_shadow(db, cid)

        db.save_safety_violation({
            "symbol": "AAPL", "side": "buy", "quantity": 10, "price": 100.0,
            "order_value": 1000.0, "strategy_id": cid, "mode": "live",
            "violations": ["max_position_size_pct exceeded"],
        })

        from quant_platform.execution import readiness as readiness_mod
        monkeypatch.setattr(
            readiness_mod.LiveReadinessPipeline, "__init__",
            lambda self, thresholds=None: setattr(
                self, "thresh",
                readiness_mod.ReadinessThresholds(
                    min_backtest_days=100, min_paper_days=0, min_shadow_days=10,
                    require_monte_carlo=False, require_alpha_tracking=False,
                    min_paper_runner_days=0,
                ),
            ),
        )

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_live_readiness_evaluation("job-1", {"__dry_run__": False})

        assert result["approved"] == 0
        assert result["blocked"] == 1
        candidate = db.get_strategy_candidate(cid)
        assert candidate["status"] != "LIVE_READY"

    def test_dry_run_readiness_evaluation_makes_no_changes(self, db):
        cid = _insert_candidate(db)
        self._promote_to_shadow(db, cid)

        orch = PipelineOrchestrator(dry_run=True)
        orch._step_live_readiness_evaluation("job-1", {"__dry_run__": True})

        candidate = db.get_strategy_candidate(cid)
        assert candidate["status"] != "LIVE_READY"
        assert db.get_readiness_reports(cid) == []


# ─────────────────────────────────────────────────────────────────────────────
# 5. Live broker adapter stays blocked
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveBrokerBlocked:
    def test_ibkr_live_adapter_broker_raises_not_implemented(self):
        adapter = IBKRLiveBrokerAdapter()
        with pytest.raises(NotImplementedError):
            adapter._broker()

    def test_ibkr_live_adapter_place_order_via_broker_raises(self):
        adapter = IBKRLiveBrokerAdapter()
        with pytest.raises(NotImplementedError):
            adapter.place_order(symbol="AAPL", side=OrderSide.BUY, quantity=1, order_type=OrderType.MARKET)

    def test_ibkr_live_adapter_reports_zero_account(self):
        adapter = IBKRLiveBrokerAdapter()
        account = adapter.get_account()
        assert account.equity == 0.0
        assert account.cash == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 6. Manual same-day pipeline idempotency (follow-up)
# ─────────────────────────────────────────────────────────────────────────────

class TestManualSameDayIdempotency:
    def test_candidate_selection_skips_same_day_duplicate_signature(self, db):
        """
        Two candidates generated under different sd_run_ids *today* with an
        identical (universe, template, factors, rules) signature must not
        both flow through candidate_selection — this is what a manual
        "Run Pipeline" click twice in one day would otherwise produce.
        """
        run_a, run_b = str(uuid.uuid4()), str(uuid.uuid4())
        cid_a = _insert_candidate(db, name="A", run_id=run_a, factors='["rsi"]', rules='{"entry":["x"]}')
        cid_b = _insert_candidate(db, name="B", run_id=run_b, factors='["rsi"]', rules='{"entry":["x"]}')

        orch = PipelineOrchestrator(dry_run=False)
        context = {
            "__dry_run__": False, "__job_id__": "job-2",
            "strategy_discovery": {"sd_run_id": run_b},
        }
        result = orch._step_candidate_selection(context)

        assert result["skipped_duplicate"] == 1
        assert cid_b not in result["candidate_ids"]
        events = db.get_candidate_events(cid_b)
        assert any(e["event_type"] == "DUPLICATE_SKIPPED" for e in events)
        # The earlier (today's other run) candidate is untouched — no rows deleted.
        assert db.get_strategy_candidate(cid_a) is not None
        assert db.get_strategy_candidate(cid_b) is not None

    def test_candidate_selection_does_not_dedupe_distinct_signatures(self, db):
        run_a, run_b = str(uuid.uuid4()), str(uuid.uuid4())
        _insert_candidate(db, name="A", run_id=run_a, factors='["rsi"]', rules='{"entry":["x"]}')
        cid_b = _insert_candidate(db, name="B", run_id=run_b, factors='["macd"]', rules='{"entry":["y"]}')

        orch = PipelineOrchestrator(dry_run=False)
        context = {
            "__dry_run__": False, "__job_id__": "job-2",
            "strategy_discovery": {"sd_run_id": run_b},
        }
        result = orch._step_candidate_selection(context)

        assert result["skipped_duplicate"] == 0
        assert cid_b in result["candidate_ids"]

    def test_scored_event_is_day_scoped_idempotent(self, db):
        cid = _insert_candidate(db)
        orch = PipelineOrchestrator(dry_run=False)
        context = {"__dry_run__": False, "__job_id__": "job-1", "candidate_selection": {"candidate_ids": [cid]}}

        orch._step_suspicion_scoring(context)
        orch._step_suspicion_scoring({**context, "__job_id__": "job-2"})

        scored_events = [e for e in db.get_candidate_events(cid) if e["event_type"] == "SCORED"]
        assert len(scored_events) == 1

    def test_rejected_by_rules_event_is_day_scoped_idempotent(self, db):
        # A candidate with terrible metrics fails every promotion threshold.
        cid = _insert_candidate(db)
        db._DB_PATH  # sanity — real db in use
        import sqlite3
        conn = sqlite3.connect(db._DB_PATH)
        conn.execute(
            "UPDATE strategy_candidates SET num_trades=1, profit_factor=0.1, max_drawdown=-0.9 WHERE id=?",
            (cid,),
        )
        conn.commit()
        conn.close()

        orch = PipelineOrchestrator(dry_run=False)
        context = {
            "__dry_run__": False,
            "suspicion_scoring": {"scores": [{"id": cid, "score": 10.0, "flags": []}]},
        }
        orch._step_paper_session_creation("job-1", context)
        orch._step_paper_session_creation("job-2", context)

        rejected_events = [e for e in db.get_candidate_events(cid) if e["event_type"] == "REJECTED_BY_RULES"]
        assert len(rejected_events) == 1


# ─────────────────────────────────────────────────────────────────────────────
# 7. Shadow decay checkpoint (follow-up)
# ─────────────────────────────────────────────────────────────────────────────

def _make_shadow_session_with_metrics(db, cid: str, *, n_sell_fills: int = 5, net_pnl_negative: bool = True) -> str:
    session_id = str(uuid.uuid4())
    db.create_shadow_session(
        session_id=session_id, strategy_id=cid, strategy_name="Strat",
        universe=["AAPL"], starting_capital=100_000.0,
    )
    equity = 100_000.0
    base_day = now_syd() - timedelta(days=6)
    for i in range(6):
        equity -= 500 if net_pnl_negative else -200
        day = (base_day + timedelta(days=i)).date().isoformat()
        db.save_shadow_pnl_snapshot(session_id, {
            "date": day, "equity": equity, "cash": equity,
            "num_positions": 0, "realised_pnl": -100 if net_pnl_negative else 50,
            "unrealised_pnl": 0, "total_pnl": -100 if net_pnl_negative else 50, "trades_today": 1,
        })
    for i in range(n_sell_fills):
        day = (base_day + timedelta(days=i)).date().isoformat()
        db.save_shadow_fill(session_id, {
            "order_id": str(uuid.uuid4()), "symbol": "AAPL", "side": "sell",
            "quantity": 10, "fill_price": 100.0, "commission": 1.0,
            "realised_pnl": -50.0 if net_pnl_negative else 50.0,
            "filled_at": f"{day}T00:00:00",
        })
    return session_id


class TestShadowDecayCheck:
    def test_flags_negative_pnl_session_as_degraded(self, db):
        cid = _insert_candidate(db)
        db.upsert_lifecycle(cid, status="shadow")
        _make_shadow_session_with_metrics(db, cid, net_pnl_negative=True)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_shadow_decay_check("job-1", {"__dry_run__": False})

        assert result["degraded"] == 1
        assert cid in result["degraded_ids"]

        events = db.get_candidate_events(cid)
        assert any(e["event_type"] == "SHADOW_DECAY_CHECK_FAILED" for e in events)
        assert any(e["event_type"] == "SHADOW_DEGRADATION_DETECTED" for e in events)

        lc = db.get_lifecycle(cid)
        assert lc["status"] in ("degraded", "watchlist")

    def test_healthy_session_is_not_flagged(self, db):
        cid = _insert_candidate(db)
        db.upsert_lifecycle(cid, status="shadow")
        _make_shadow_session_with_metrics(db, cid, net_pnl_negative=False)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_shadow_decay_check("job-1", {"__dry_run__": False})

        assert result["degraded"] == 0
        assert cid not in result["degraded_ids"]
        lc = db.get_lifecycle(cid)
        assert lc["status"] == "shadow"

    def test_repeated_runner_errors_trigger_degradation(self, db):
        cid = _insert_candidate(db)
        db.upsert_lifecycle(cid, status="shadow")
        session_id = str(uuid.uuid4())
        db.create_shadow_session(
            session_id=session_id, strategy_id=cid, strategy_name="Strat",
            universe=["AAPL"], starting_capital=100_000.0,
        )
        for _ in range(3):
            db.save_candidate_event({
                "candidate_id": cid, "event_type": "SHADOW_RUNNER_ERROR",
                "reason": "market data fetch failed", "metadata": {}, "job_id": "job-x", "dry_run": False,
            })

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_shadow_decay_check("job-1", {"__dry_run__": False})

        assert result["degraded"] == 1
        lc = db.get_lifecycle(cid)
        assert lc["status"] == "degraded"  # hard signal — error count alone forces DEGRADED, not WATCHLIST

    def test_dry_run_makes_no_persistent_changes(self, db):
        cid = _insert_candidate(db)
        db.upsert_lifecycle(cid, status="shadow")
        _make_shadow_session_with_metrics(db, cid, net_pnl_negative=True)

        orch = PipelineOrchestrator(dry_run=True)
        result = orch._step_shadow_decay_check("job-1", {"__dry_run__": True})

        assert result["degraded"] == 1  # still detected...
        assert db.get_candidate_events(cid) == []  # ...but nothing persisted
        assert db.get_lifecycle(cid)["status"] == "shadow"  # ...and lifecycle unchanged

    def test_degraded_shadow_strategy_cannot_become_live_ready(self, db, monkeypatch):
        cid = _insert_candidate(db, train_sharpe=1.5, oos_sharpe=1.2, n_equity_points=300)
        db.upsert_lifecycle(cid, status="shadow")
        _make_shadow_session_with_metrics(db, cid, net_pnl_negative=True)

        orch = PipelineOrchestrator(dry_run=False)
        # Run the decay check first, exactly as the real pipeline would.
        orch._step_shadow_decay_check("job-1", {"__dry_run__": False})
        assert db.get_lifecycle(cid)["status"] in ("degraded", "watchlist")

        # Loosen readiness thresholds so the *only* reason it could be blocked
        # is the shadow-decay lifecycle guard, not an unrelated threshold miss.
        from quant_platform.execution import readiness as readiness_mod
        monkeypatch.setattr(
            readiness_mod.LiveReadinessPipeline, "__init__",
            lambda self, thresholds=None: setattr(
                self, "thresh",
                readiness_mod.ReadinessThresholds(
                    min_backtest_days=100, min_paper_days=0, min_shadow_days=0,
                    require_monte_carlo=False, require_alpha_tracking=False,
                    min_paper_runner_days=0,
                ),
            ),
        )
        monkeypatch.setattr(database, "count_recent_safety_violations", lambda hours=24: 0)
        monkeypatch.setattr(database, "count_critical_reconciliation_mismatches", lambda: 0)

        result = orch._step_live_readiness_evaluation("job-1", {"__dry_run__": False})

        assert result["approved"] == 0
        assert result["blocked"] == 1
        assert result["blocked_info"][0]["blocking_stage"] == "shadow_decay"
        candidate = db.get_strategy_candidate(cid)
        assert candidate["status"] != "LIVE_READY"


# ─────────────────────────────────────────────────────────────────────────────
# 7. Profitability validation stage (Phase 4.9)
# ─────────────────────────────────────────────────────────────────────────────

def _passing_ac_result(strategy_id: str) -> AfterCostResult:
    return AfterCostResult(
        strategy_id=strategy_id, source_data_type=SOURCE_SHADOW, trade_count=10,
        net_return_after_costs=0.02, edge_after_cost_bps=15.0, after_cost_sharpe=1.2,
        after_cost_max_drawdown=0.05, fill_rate=None, rejected_order_rate=None,
        insufficient_data=False,
    )


def _failing_ac_result(strategy_id: str) -> AfterCostResult:
    return AfterCostResult(
        strategy_id=strategy_id, source_data_type=SOURCE_SHADOW, trade_count=10,
        net_return_after_costs=-0.01, edge_after_cost_bps=-5.0, after_cost_sharpe=0.1,
        after_cost_max_drawdown=0.05, fill_rate=None, rejected_order_rate=None,
        insufficient_data=False,
    )


def _passing_wf_result(strategy_id: str) -> WalkForwardResult:
    return WalkForwardResult(
        strategy_id=strategy_id, walk_forward_pass_rate=0.8,
        number_of_valid_windows=5, number_of_failed_windows=1, insufficient_data=False,
    )


def _passing_of_result(strategy_id: str) -> OverfittingResult:
    return OverfittingResult(
        strategy_id=strategy_id, family_key="k", family_size=1, overfitting_risk_level=RISK_LOW,
    )


class TestProfitabilityValidationStage:
    def _patch_passing(self, monkeypatch):
        monkeypatch.setattr(orchestrator_mod, "compute_after_cost_performance",
                             lambda sid, **kw: _passing_ac_result(sid))
        monkeypatch.setattr(PipelineOrchestrator, "_run_walk_forward_for_candidate",
                             lambda self, sid, cand: _passing_wf_result(sid))
        monkeypatch.setattr(orchestrator_mod, "evaluate_overfitting_risk",
                             lambda cand, pop: _passing_of_result(cand["id"]))

    def test_passing_profitability_validation_persists_pass_and_emits_event(self, db, monkeypatch):
        cid = _insert_candidate(db)
        _promote_to_shadow(db, cid)
        self._patch_passing(monkeypatch)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_profitability_validation("job-1", {"__dry_run__": False})

        assert result["checked"] == 1
        assert result["passed"] == 1
        assert result["failed"] == 0
        assert result["skipped_insufficient_data"] == 0

        row = db.get_latest_profitability_validation(cid)
        assert row is not None
        assert row["passed"] == 1
        assert row["source_data_type"] == SOURCE_SHADOW

        events = db.get_candidate_events(cid)
        assert any(e["event_type"] == "PROFITABILITY_VALIDATION_PASSED" for e in events)

    def test_failing_profitability_validation_blocks_live_ready(self, db, monkeypatch):
        cid = _insert_candidate(db, train_sharpe=1.5, oos_sharpe=1.2, n_equity_points=300)
        _promote_to_shadow(db, cid)
        monkeypatch.setattr(orchestrator_mod, "compute_after_cost_performance",
                             lambda sid, **kw: _failing_ac_result(sid))
        monkeypatch.setattr(PipelineOrchestrator, "_run_walk_forward_for_candidate",
                             lambda self, sid, cand: _passing_wf_result(sid))
        monkeypatch.setattr(orchestrator_mod, "evaluate_overfitting_risk",
                             lambda cand, pop: _passing_of_result(cand["id"]))

        orch = PipelineOrchestrator(dry_run=False)
        pv_result = orch._step_profitability_validation("job-1", {"__dry_run__": False})
        assert pv_result["failed"] == 1

        events = db.get_candidate_events(cid)
        failed_events = [e for e in events if e["event_type"] == "PROFITABILITY_VALIDATION_FAILED"]
        assert len(failed_events) == 1
        assert "after_cost_sharpe" in failed_events[0]["reason"] or "net_return_after_costs" in failed_events[0]["reason"]

        # live_readiness_evaluation must refuse this strategy even though its
        # own thresholds would otherwise pass — the profitability guard is
        # checked before the readiness pipeline ever runs.
        monkeypatch.setattr(database, "count_recent_safety_violations", lambda hours=24: 0)
        monkeypatch.setattr(database, "count_critical_reconciliation_mismatches", lambda: 0)
        from quant_platform.execution import readiness as readiness_mod
        monkeypatch.setattr(
            readiness_mod.LiveReadinessPipeline, "__init__",
            lambda self, thresholds=None: setattr(
                self, "thresh",
                readiness_mod.ReadinessThresholds(
                    min_backtest_days=100, min_paper_days=0, min_shadow_days=0,
                    require_monte_carlo=False, require_alpha_tracking=False,
                    min_paper_runner_days=0,
                ),
            ),
        )
        readiness_result = orch._step_live_readiness_evaluation("job-1", {"__dry_run__": False})
        assert readiness_result["approved"] == 0
        assert readiness_result["blocked"] == 1
        assert readiness_result["blocked_info"][0]["blocking_stage"] == "profitability_validation"
        candidate = db.get_strategy_candidate(cid)
        assert candidate["status"] != "LIVE_READY"

    def test_passing_profitability_validation_allows_live_readiness_to_proceed(self, db, monkeypatch):
        cid = _insert_candidate(db, train_sharpe=1.5, oos_sharpe=1.2, n_equity_points=300)
        _promote_to_shadow(db, cid)
        self._patch_passing(monkeypatch)

        orch = PipelineOrchestrator(dry_run=False)
        orch._step_profitability_validation("job-1", {"__dry_run__": False})

        monkeypatch.setattr(database, "count_recent_safety_violations", lambda hours=24: 0)
        monkeypatch.setattr(database, "count_critical_reconciliation_mismatches", lambda: 0)
        from quant_platform.execution import readiness as readiness_mod
        monkeypatch.setattr(
            readiness_mod.LiveReadinessPipeline, "__init__",
            lambda self, thresholds=None: setattr(
                self, "thresh",
                readiness_mod.ReadinessThresholds(
                    min_backtest_days=100, min_paper_days=0, min_shadow_days=10,
                    require_monte_carlo=False, require_alpha_tracking=False,
                    min_paper_runner_days=0,
                ),
            ),
        )
        readiness_result = orch._step_live_readiness_evaluation("job-1", {"__dry_run__": False})

        # It must NOT be blocked at the profitability stage specifically —
        # it may still be evaluated (and even approved) by the readiness pipeline.
        blocking_stages = [b["blocking_stage"] for b in readiness_result["blocked_info"]]
        assert "profitability_validation" not in blocking_stages

    def test_idempotent_same_day_rerun_does_not_duplicate_events_or_rows(self, db, monkeypatch):
        cid = _insert_candidate(db)
        _promote_to_shadow(db, cid)
        self._patch_passing(monkeypatch)

        orch = PipelineOrchestrator(dry_run=False)
        orch._step_profitability_validation("job-1", {"__dry_run__": False})
        orch._step_profitability_validation("job-2", {"__dry_run__": False})

        events = [e for e in db.get_candidate_events(cid) if e["event_type"] == "PROFITABILITY_VALIDATION_PASSED"]
        assert len(events) == 1

        rows = db.get_profitability_validations(cid)
        assert len(rows) == 1  # UPSERT by (strategy_id, trading_date), not a new row per run

    def test_degraded_strategies_are_skipped(self, db, monkeypatch):
        cid = _insert_candidate(db)
        _promote_to_shadow(db, cid)
        AutonomousLifecycleManager().transition(
            cid, StrategyLifecycleState.DEGRADED, "test setup",
            triggered_by="test", current_state=StrategyLifecycleState.SHADOW.value,
        )
        self._patch_passing(monkeypatch)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_profitability_validation("job-1", {"__dry_run__": False})

        assert result["checked"] == 0
        assert db.get_latest_profitability_validation(cid) is None

    def test_retired_strategies_are_skipped(self, db, monkeypatch):
        cid = _insert_candidate(db)
        _promote_to_shadow(db, cid)
        mgr = AutonomousLifecycleManager()
        mgr.transition(cid, StrategyLifecycleState.DEGRADED, "t", triggered_by="test", current_state="shadow")
        mgr.transition(cid, StrategyLifecycleState.RETIRED, "t", triggered_by="test", current_state="degraded")
        self._patch_passing(monkeypatch)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_profitability_validation("job-1", {"__dry_run__": False})

        assert result["checked"] == 0

    def test_insufficient_data_is_skipped_not_failed(self, db, monkeypatch):
        cid = _insert_candidate(db)
        _promote_to_shadow(db, cid)
        insufficient = AfterCostResult(
            strategy_id=cid, source_data_type="NONE", trade_count=0, insufficient_data=True,
            notes=["not enough trades"],
        )
        monkeypatch.setattr(orchestrator_mod, "compute_after_cost_performance", lambda sid, **kw: insufficient)

        orch = PipelineOrchestrator(dry_run=False)
        result = orch._step_profitability_validation("job-1", {"__dry_run__": False})

        assert result["checked"] == 1
        assert result["skipped_insufficient_data"] == 1
        assert result["passed"] == 0
        assert result["failed"] == 0

        row = db.get_latest_profitability_validation(cid)
        assert row["passed"] == 0
        assert "insufficient_data" in row["fail_reasons"]

    def test_dry_run_does_not_persist_or_emit_events(self, db, monkeypatch):
        cid = _insert_candidate(db)
        _promote_to_shadow(db, cid)
        self._patch_passing(monkeypatch)

        orch = PipelineOrchestrator(dry_run=True)
        orch._step_profitability_validation("job-1", {"__dry_run__": True})

        assert db.get_latest_profitability_validation(cid) is None
        assert db.get_candidate_events(cid) == []
