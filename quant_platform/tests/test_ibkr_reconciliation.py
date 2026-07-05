"""
Tests for the IBKR paper-account operational layer (Phase 4.8):
  execution/ibkr_paper_pipeline.py, the 6 new autonomous pipeline steps, and
  the per-strategy reconciliation extension to execution/reconciliation.py.

Safety invariants exercised here:
  - No order is ever submitted with a non-DU account_id
  - Kill switch blocks every submission path
  - Duplicate orders for the same (strategy_id, symbol, trading_date,
    signal_version) are impossible, including across a simulated process
    restart
  - An unauthenticated gateway blocks submission
  - Degraded/watchlist/paused strategies never reach order generation
  - IBKRLiveBrokerAdapter remains fully blocked
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
_YF_STUB = MagicMock()
_YF_STUB.download.return_value = pd.DataFrame()
sys.modules.setdefault("yfinance", _YF_STUB)

from quant_platform.core import database
from quant_platform.core.timeutils import now_syd, today_syd
from quant_platform.execution import ibkr_paper_pipeline as pipe
from quant_platform.execution.adapters import IBKRLiveBrokerAdapter
from quant_platform.execution.brokers.base import (
    Account, Order, OrderSide, OrderStatus, OrderType, Position,
)


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "test_ibkr_recon.db"
    database.init(str(db_path))
    yield database


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_adapter(account_id: str = "DU9999999", authenticated: bool = True, connected: bool = True) -> MagicMock:
    adapter = MagicMock()
    adapter.account_id = account_id
    adapter.health.return_value = {"reachable": connected, "authenticated": authenticated}
    adapter.get_position.return_value = None
    adapter.get_all_positions.return_value = []
    adapter.get_open_orders.return_value = []
    adapter.get_account.return_value = Account(
        broker="ibkr_paper", equity=100_000.0, cash=100_000.0, buying_power=100_000.0, num_positions=0,
    )
    # Default terminal state for an order that's no longer open — tests that
    # care about a specific outcome (partial/cancelled/rejected) override
    # adapter.get_order.return_value themselves.
    adapter.get_order.return_value = Order(
        order_id="broker-order", symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET,
        quantity=10, limit_price=None, stop_price=None, status=OrderStatus.FILLED,
        filled_quantity=10, avg_fill_price=100.0, commission=1.0,
    )
    return adapter


def _mock_svc(approved: bool = True, status: OrderStatus = OrderStatus.FILLED, order_id: str = "ord-1", rejection_reason: str = "") -> MagicMock:
    svc = MagicMock()
    order = MagicMock()
    order.order_id = order_id
    order.status = status
    order.notes = rejection_reason
    safety = MagicMock()
    safety.approved = approved
    safety.rejection_reason = rejection_reason
    result = MagicMock()
    result.order = order
    result.safety = safety
    svc.submit.return_value = result
    return svc


def _make_decision(db, strategy_id: str = None, symbol: str = "AAPL", trading_date: str = None) -> dict:
    strategy_id = strategy_id or str(uuid.uuid4())
    trading_date = trading_date or today_syd().isoformat()
    decision = {
        "id": str(uuid.uuid4()), "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal": "BUY", "signal_version": "1",
        "target_position": 10, "current_position": 0, "order_side": "buy",
        "quantity": 10, "estimated_price": 100.0, "risk_result": {},
        "status": "generated", "reason": "",
        "idempotency_key": pipe._idempotency_key(strategy_id, trading_date, symbol, "BUY", "1"),
    }
    decision["id"] = db.save_ibkr_paper_decision(decision)
    return decision


def _insert_candidate(db, *, name="Strat", universe="FAANG", status="IB_PAPER_ACTIVE") -> str:
    import json
    import sqlite3
    cid = str(uuid.uuid4())
    conn = sqlite3.connect(db._DB_PATH)
    conn.execute(
        """INSERT INTO strategy_candidates
           (id, run_id, name, universe, factors, rules, template, status,
            filter_passed, dry_run, created_at, ranking_score)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0, datetime('now'), 1.0)""",
        (cid, str(uuid.uuid4()), name, universe, "[]", "{}", "test_template", status),
    )
    conn.commit()
    conn.close()
    return cid


# ─────────────────────────────────────────────────────────────────────────────
# 1. Account safety — non-DU account blocks submission
# ─────────────────────────────────────────────────────────────────────────────

class TestAccountSafety:
    def test_non_du_account_blocks_submission(self, db):
        decision = _make_decision(db)
        adapter = _mock_adapter(account_id="U1234567")  # live-style account id
        svc = _mock_svc()

        result = pipe.submit_decision(decision, adapter, svc)

        assert result["submitted"] is False
        assert result["reason"] == "account_not_paper"
        svc.submit.assert_not_called()
        stored = db.get_ibkr_paper_decision_by_key(decision["idempotency_key"])
        assert stored["status"] == "rejected_account_safety"

    def test_du_account_proceeds_to_submission(self, db):
        decision = _make_decision(db)
        adapter = _mock_adapter(account_id="DU9999999")
        svc = _mock_svc()

        result = pipe.submit_decision(decision, adapter, svc)

        assert result["submitted"] is True
        svc.submit.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Kill switch blocks submission
# ─────────────────────────────────────────────────────────────────────────────

class TestKillSwitch:
    def test_kill_switch_blocks_submission(self, db, monkeypatch):
        monkeypatch.setattr(pipe, "kill_switch_active", lambda: True)
        decision = _make_decision(db)
        adapter = _mock_adapter()
        svc = _mock_svc()

        result = pipe.submit_decision(decision, adapter, svc)

        assert result["submitted"] is False
        assert result["reason"] == "kill_switch_active"
        svc.submit.assert_not_called()
        stored = db.get_ibkr_paper_decision_by_key(decision["idempotency_key"])
        assert stored["status"] == "rejected_kill_switch"

    def test_kill_switch_blocks_decision_generation(self, db, monkeypatch):
        monkeypatch.setattr(pipe, "kill_switch_active", lambda: True)
        cid = _insert_candidate(db)
        candidate = db.get_strategy_candidate(cid)
        adapter = _mock_adapter()

        decisions = pipe.generate_decisions(candidate, adapter)

        assert len(decisions) == 1
        assert decisions[0]["status"] == "rejected_kill_switch"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Duplicate order protection (incl. simulated process restart)
# ─────────────────────────────────────────────────────────────────────────────

class TestDuplicateProtection:
    def test_no_duplicate_order_same_strategy_symbol_date(self, db):
        decision = _make_decision(db)
        adapter = _mock_adapter()
        svc = _mock_svc()

        first = pipe.submit_decision(decision, adapter, svc)
        second = pipe.submit_decision(decision, adapter, svc)

        assert first["submitted"] is True
        assert second["submitted"] is False
        assert second["reason"] == "duplicate_order_exists"
        svc.submit.assert_called_once()  # never called a second time

    def test_ec2_runner_restart_does_not_duplicate_order(self, db):
        """
        Simulates the orchestrator's order-submission step running twice in a
        row (e.g. the EC2 process restarted mid-run and re-read the same
        'generated' decisions from the DB) — the second pass must submit
        nothing new.
        """
        decision = _make_decision(db)
        adapter = _mock_adapter()
        svc = _mock_svc()

        pending = [d for d in db.get_ibkr_paper_decisions(trading_date=decision["trading_date"], limit=10)
                   if d["status"] == "generated"]
        assert len(pending) == 1

        # First "process" runs the submission step
        r1 = pipe.submit_decision(pending[0], adapter, svc)
        assert r1["submitted"] is True

        # Simulated restart: re-fetch decisions fresh from the DB and re-run
        # the exact same submission logic again.
        pending_after_restart = [d for d in db.get_ibkr_paper_decisions(trading_date=decision["trading_date"], limit=10)]
        assert pending_after_restart[0]["status"] == "submitted"  # already marked — won't be re-picked-up
        # Even if something did try to resubmit it, the DB-level UNIQUE guard holds:
        r2 = pipe.submit_decision(pending_after_restart[0], adapter, svc)
        assert r2["submitted"] is False
        assert svc.submit.call_count == 1

    def test_db_unique_constraint_blocks_duplicate_order_row(self, db):
        decision = _make_decision(db)
        order_id_1 = db.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": decision["strategy_id"],
            "trading_date": decision["trading_date"], "symbol": decision["symbol"],
            "signal_version": "1", "broker_order_id": "b1", "local_order_id": str(uuid.uuid4()),
            "status": "submitted",
        })
        order_id_2 = db.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": decision["strategy_id"],
            "trading_date": decision["trading_date"], "symbol": decision["symbol"],
            "signal_version": "1", "broker_order_id": "b2", "local_order_id": str(uuid.uuid4()),
            "status": "submitted",
        })
        assert order_id_1 is not None
        assert order_id_2 is None  # second insert blocked at the DB layer


# ─────────────────────────────────────────────────────────────────────────────
# 4. Unauthenticated gateway blocks submission
# ─────────────────────────────────────────────────────────────────────────────

class TestAuthGate:
    def test_unauthenticated_gateway_blocks_submission(self, db):
        decision = _make_decision(db)
        adapter = _mock_adapter(authenticated=False)
        svc = _mock_svc()

        result = pipe.submit_decision(decision, adapter, svc)

        assert result["submitted"] is False
        assert result["reason"] == "not_authenticated"
        svc.submit.assert_not_called()

    def test_unauthenticated_gateway_blocks_decision_generation(self, db, monkeypatch):
        # The market-hours gate runs before the auth gate and reads the wall
        # clock; pin it open so this test is deterministic outside NYSE hours.
        monkeypatch.setattr(pipe, "_is_market_hours", lambda cfg=None: True)
        cid = _insert_candidate(db)
        candidate = db.get_strategy_candidate(cid)
        adapter = _mock_adapter(authenticated=False)

        decisions = pipe.generate_decisions(candidate, adapter)

        assert len(decisions) == 1
        assert decisions[0]["status"] == "rejected_auth"

    def test_gateway_unreachable_blocks_submission(self, db):
        decision = _make_decision(db)
        adapter = _mock_adapter()
        adapter.health.side_effect = ConnectionError("gateway down")
        svc = _mock_svc()

        result = pipe.submit_decision(decision, adapter, svc)

        assert result["submitted"] is False
        assert result["reason"] == "gateway_unreachable"
        svc.submit.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Sync updates order status
# ─────────────────────────────────────────────────────────────────────────────

class TestSync:
    def test_sync_marks_no_longer_open_order_as_filled(self, db):
        strategy_id = str(uuid.uuid4())
        trading_date = today_syd().isoformat()
        decision = _make_decision(db, strategy_id=strategy_id, trading_date=trading_date)
        order_id = db.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id,
            "trading_date": trading_date, "symbol": "AAPL", "signal_version": "1",
            "broker_order_id": "broker-42", "local_order_id": str(uuid.uuid4()),
            "status": "submitted",
        })
        assert order_id is not None

        adapter = _mock_adapter()
        adapter.get_open_orders.return_value = []  # no longer open -> filled

        result = pipe.run_sync(adapter)

        assert result["synced"] is True
        assert result["orders_updated"] == 1
        stored = db.get_ibkr_paper_order(strategy_id, "AAPL", trading_date)
        assert stored["status"] == "filled"

    def test_sync_leaves_still_open_order_unchanged(self, db):
        strategy_id = str(uuid.uuid4())
        trading_date = today_syd().isoformat()
        decision = _make_decision(db, strategy_id=strategy_id, trading_date=trading_date)
        db.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id,
            "trading_date": trading_date, "symbol": "AAPL", "signal_version": "1",
            "broker_order_id": "broker-77", "local_order_id": str(uuid.uuid4()),
            "status": "submitted",
        })
        adapter = _mock_adapter()
        open_order = MagicMock()
        open_order.order_id = "broker-77"
        adapter.get_open_orders.return_value = [open_order]

        result = pipe.run_sync(adapter)

        assert result["orders_updated"] == 0
        stored = db.get_ibkr_paper_order(strategy_id, "AAPL", trading_date)
        assert stored["status"] == "submitted"

    def test_sync_writes_account_snapshot(self, db):
        adapter = _mock_adapter()
        result = pipe.run_sync(adapter)
        assert result["synced"] is True
        snap = db.get_latest_ibkr_account_snapshot()
        assert snap is not None
        assert snap["equity"] == 100_000.0

    def test_sync_skips_when_not_authenticated(self, db):
        adapter = _mock_adapter(authenticated=False)
        result = pipe.run_sync(adapter)
        assert result["synced"] is False
        assert result["reason"] == "not_authenticated"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Reconciliation pass / fail
# ─────────────────────────────────────────────────────────────────────────────

class TestReconciliation:
    def _filled_order(self, db, strategy_id, symbol, qty, side, price="100.0"):
        trading_date = today_syd().isoformat()
        decision = {
            "id": str(uuid.uuid4()), "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal": "BUY" if side == "buy" else "SELL", "signal_version": "1",
            "target_position": qty, "current_position": 0, "order_side": side,
            "quantity": qty, "estimated_price": float(price), "risk_result": {},
            "status": "submitted", "reason": "",
            "idempotency_key": pipe._idempotency_key(strategy_id, trading_date, symbol, side, "1"),
        }
        decision["id"] = db.save_ibkr_paper_decision(decision)
        db.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal_version": "1", "broker_order_id": "b-" + decision["id"][:8],
            "local_order_id": str(uuid.uuid4()), "status": "filled",
        })
        return decision

    def test_reconciliation_passes_when_positions_match(self, db):
        cid = _insert_candidate(db)
        self._filled_order(db, cid, "AAPL", 10, "buy")
        adapter = _mock_adapter()
        adapter.get_position.return_value = Position(
            symbol="AAPL", quantity=10, avg_cost=100.0, market_value=1000.0,
            unrealised_pnl=0.0, unrealised_pnl_pct=0.0,
        )

        result = pipe.run_strategy_reconciliation(cid, adapter)

        assert result["status"] == "ok"
        assert result["mismatches"] == []

    def test_reconciliation_fails_when_positions_mismatch(self, db):
        cid = _insert_candidate(db)
        self._filled_order(db, cid, "AAPL", 10, "buy")
        adapter = _mock_adapter()
        adapter.get_position.return_value = Position(
            symbol="AAPL", quantity=3, avg_cost=100.0, market_value=300.0,  # IBKR reports far fewer shares
            unrealised_pnl=0.0, unrealised_pnl_pct=0.0,
        )

        result = pipe.run_strategy_reconciliation(cid, adapter)

        assert result["status"] == "critical"
        assert len(result["mismatches"]) == 1
        assert result["mismatches"][0]["symbol"] == "AAPL"

        warnings = db.get_reconciliation_warnings_for_strategy(cid)
        assert len(warnings) == 1
        assert warnings[0]["severity"] == "critical"

    def test_reconciliation_failure_pauses_strategy_via_pipeline_step(self, db):
        """Full orchestrator step: a failed per-strategy reconciliation must
        pause the strategy and emit IBKR_RECONCILIATION_FAILED."""
        from quant_platform.autonomous.orchestrator import PipelineOrchestrator

        cid = _insert_candidate(db, status="IB_PAPER_ACTIVE")
        self._filled_order(db, cid, "AAPL", 10, "buy")

        adapter = _mock_adapter()
        adapter.get_position.return_value = Position(
            symbol="AAPL", quantity=0, avg_cost=0.0, market_value=0.0,
            unrealised_pnl=0.0, unrealised_pnl_pct=0.0,
        )

        import quant_platform.autonomous.orchestrator as orch_mod
        orch_mod._ibkr_adapter = adapter
        orch_mod._ibkr_svc = MagicMock()
        try:
            orch = PipelineOrchestrator(dry_run=False)
            result = orch._step_ibkr_reconciliation("job-1", {"__dry_run__": False})
        finally:
            orch_mod._ibkr_adapter = None
            orch_mod._ibkr_svc = None

        assert result["failed"] == 1
        assert cid in result["failed_ids"]
        candidate = db.get_strategy_candidate(cid)
        assert candidate["status"] == "IB_PAPER_PAUSED"
        events = db.get_candidate_events(cid)
        assert any(e["event_type"] == "IBKR_RECONCILIATION_FAILED" for e in events)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Degraded / watchlist strategies cannot submit IBKR paper orders
# ─────────────────────────────────────────────────────────────────────────────

class TestDegradedStrategiesBlocked:
    def test_ib_paper_paused_status_blocks_decision_generation(self, db):
        cid = _insert_candidate(db, status="IB_PAPER_PAUSED")
        candidate = db.get_strategy_candidate(cid)
        adapter = _mock_adapter()

        decisions = pipe.generate_decisions(candidate, adapter)

        assert len(decisions) == 1
        assert decisions[0]["status"] == "rejected_degraded"

    def test_degraded_lifecycle_blocks_decision_generation(self, db):
        cid = _insert_candidate(db, status="IB_PAPER_ACTIVE")
        db.upsert_lifecycle(cid, status="degraded")
        candidate = db.get_strategy_candidate(cid)
        adapter = _mock_adapter()

        decisions = pipe.generate_decisions(candidate, adapter)

        assert len(decisions) == 1
        assert decisions[0]["status"] == "rejected_degraded"

    def test_watchlist_lifecycle_blocks_eligibility(self, db):
        cid = _insert_candidate(db, status="PAPER_TRADING")
        db.upsert_lifecycle(cid, status="watchlist")
        candidate = db.get_strategy_candidate(cid)

        qualifies, reasons = pipe.check_eligibility(candidate)

        assert qualifies is False
        assert any("watchlist" in r for r in reasons)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Live broker adapter remains blocked
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveBrokerBlocked:
    def test_ibkr_live_adapter_broker_raises_not_implemented(self):
        adapter = IBKRLiveBrokerAdapter()
        with pytest.raises(NotImplementedError):
            adapter._broker()

    def test_ibkr_live_adapter_place_order_raises(self):
        adapter = IBKRLiveBrokerAdapter()
        with pytest.raises(NotImplementedError):
            adapter.place_order(symbol="AAPL", side=OrderSide.BUY, quantity=1, order_type=OrderType.MARKET)

    def test_ibkr_paper_pipeline_never_imports_live_adapter(self):
        import quant_platform.execution.ibkr_paper_pipeline as module
        assert "IBKRLiveBrokerAdapter" not in dir(module)
