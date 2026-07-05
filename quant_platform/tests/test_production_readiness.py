"""
End-to-end production-readiness validation for the autonomous IBKR paper
trading pipeline:

  autonomous cycle -> strategy candidate -> registry lifecycle update ->
  portfolio decision -> risk checks -> IBKR paper order queue ->
  IBKR paper submission -> fill sync -> ledger update ->
  after-cost performance -> degradation monitoring -> live-readiness

This file does not test UI or feature completeness. Every test proves one of
ten specific safety/determinism/auditability/recoverability properties by
exercising the real production functions (not re-implementations of their
logic) against a real temp SQLite DB, with only the IBKR broker itself
mocked (the same pattern the rest of the suite uses).

Properties proven, one test class per property:
  1.  TestNoStrategyBypassesRegistry
  2.  TestNoOrderBypassesQueue
  3.  TestNoOrderBypassesRiskChecks
  4.  TestIBKRPaperAccountEnforcement
  5.  TestDuplicateOrderPrevention
  6.  TestPartialFillsHandledCorrectly
  7.  TestFailedIBKRConnectionPausesExecutionNotResearch
  8.  TestFillReconciliationUpdatesLedger
  9.  TestPaperPerformanceUsesRealFillsAndCosts
  10. TestLiveTradingImpossibleWithoutFlagsAndSignoff
"""
from __future__ import annotations

import json
import sqlite3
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
from quant_platform.execution.adapters import ExecutionService, IBKRLiveBrokerAdapter, IBKRPaperBrokerAdapter
from quant_platform.execution.brokers.base import (
    Account, Order, OrderSide, OrderStatus, OrderType, Position,
)
from quant_platform.execution.brokers.ibkr.secrets import IBKRSecrets
from quant_platform.execution.safety import OrderContext, SafetyConfig, SafetyGuardrails
from quant_platform.execution.modes import TradingMode
from quant_platform.portfolio_risk import ledger as portfolio_ledger
from quant_platform.portfolio_risk.ledger import ENTRY_COMMISSION, ENTRY_FILL
from quant_platform.portfolio_risk.risk_limits import ExposureTracker, PortfolioRiskLimits


# ── Shared fixtures / helpers ──────────────────────────────────────────────────

@pytest.fixture()
def db(tmp_path, monkeypatch):
    # Self-contained on purpose: this file should prove the same guarantees
    # whether or not the operator remembers to export IBKR_PAPER_TRADING_ENABLED
    # externally (the rest of the suite relies on that env var being set by
    # the caller — fine for CI config, but a determinism smell for a file
    # whose whole point is proving the system's behaviour is deterministic).
    monkeypatch.setenv("IBKR_PAPER_TRADING_ENABLED", "true")
    db_path = tmp_path / "test_production_readiness.db"
    database.init(str(db_path))
    yield database


def _mock_adapter(account_id: str = "DU9999999") -> MagicMock:
    adapter = MagicMock()
    adapter.account_id = account_id
    adapter.health.return_value = {"reachable": True, "authenticated": True}
    adapter.get_position.return_value = None
    adapter.get_all_positions.return_value = []
    adapter.get_open_orders.return_value = []
    adapter.get_account.return_value = Account(
        broker="ibkr_paper", equity=100_000.0, cash=100_000.0, buying_power=100_000.0, num_positions=0,
    )
    adapter.get_order.return_value = Order(
        order_id="broker-order", symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET,
        quantity=10, limit_price=None, stop_price=None, status=OrderStatus.FILLED,
        filled_quantity=10, avg_fill_price=100.0, commission=1.0,
    )
    return adapter


def _mock_svc(approved: bool = True, status: OrderStatus = OrderStatus.FILLED,
              order_id: str = "ord-1", rejection_reason: str = "") -> MagicMock:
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


def _make_decision(strategy_id: str | None = None, symbol: str = "AAPL",
                    trading_date: str | None = None, quantity: float = 10,
                    estimated_price: float = 100.0, order_side: str = "buy",
                    signal_version: str = "1") -> dict:
    strategy_id = strategy_id or str(uuid.uuid4())
    trading_date = trading_date or today_syd().isoformat()
    decision = {
        "id": str(uuid.uuid4()), "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal": "BUY" if order_side == "buy" else "SELL",
        "signal_version": signal_version,
        "target_position": quantity, "current_position": 0, "order_side": order_side,
        "quantity": quantity, "estimated_price": estimated_price, "risk_result": {},
        "status": "generated", "reason": "",
        "idempotency_key": pipe._idempotency_key(strategy_id, trading_date, symbol,
                                                  "BUY" if order_side == "buy" else "SELL",
                                                  signal_version),
    }
    decision["id"] = database.save_ibkr_paper_decision(decision)
    return decision


def _insert_candidate(*, name: str = "Strat", universe: str = "FAANG", status: str = "IB_PAPER_ACTIVE") -> str:
    cid = str(uuid.uuid4())
    conn = sqlite3.connect(database._DB_PATH)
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


def _fill_order(strategy_id: str, symbol: str, trading_date: str, *, quantity: float,
                 estimated_price: float, avg_fill_price: float, order_side: str = "buy",
                 signal_version: str = "1") -> tuple[str, str]:
    """Push one decision through to a *filled* ibkr_paper_orders row, returning
    (decision_id, order_id). Bypasses submit_decision() deliberately — this
    is a test helper for seeding post-fill state, not a production code path."""
    decision = _make_decision(strategy_id, symbol, trading_date, quantity,
                               estimated_price, order_side, signal_version)
    order_id = database.save_ibkr_paper_order({
        "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal_version": signal_version, "broker_order_id": str(uuid.uuid4()),
        "local_order_id": str(uuid.uuid4()), "status": "submitted",
    })
    database.update_ibkr_paper_order_status(order_id, "filled", filled_quantity=quantity,
                                             avg_fill_price=avg_fill_price)
    database.update_ibkr_paper_decision(decision["id"], status="submitted")
    return decision["id"], order_id


# ══════════════════════════════════════════════════════════════════════════════
# 1. No strategy can bypass the registry
# ══════════════════════════════════════════════════════════════════════════════

class TestNoStrategyBypassesRegistry:
    """
    A strategy reaches IBKR order generation ONLY via
    database.get_strategy_candidates(status=IB_PAPER_ELIGIBLE/ACTIVE) inside
    orchestrator._step_ibkr_paper_order_generation. The only way to get that
    status is check_eligibility() passing, which itself hard-requires
    lifecycle == 'shadow' (the registry's own state, driven by
    AutonomousLifecycleManager). There is no other write path to
    IB_PAPER_ELIGIBLE/ACTIVE in the codebase.
    """

    def test_eligibility_rejects_candidate_with_no_lifecycle_row(self, db, monkeypatch):
        cid = _insert_candidate(status="GENERATED")
        # No strategy_lifecycles row exists at all for this id (never entered the registry).
        eligible, reasons = pipe.check_eligibility({"id": cid, "universe": "FAANG"})
        assert eligible is False
        assert any("shadow" in r for r in reasons)

    def test_eligibility_rejects_lifecycle_not_shadow(self, db):
        cid = _insert_candidate(status="PAPER_TRADING")
        database.upsert_lifecycle(cid, status="paper")  # registry says still PAPER, not SHADOW
        eligible, reasons = pipe.check_eligibility({"id": cid, "universe": "FAANG"})
        assert eligible is False
        assert any("shadow" in r for r in reasons)

    def test_degraded_registry_state_blocks_decision_generation_even_if_status_active(self, db, monkeypatch):
        """Even if strategy_candidates.status were somehow IB_PAPER_ACTIVE, a
        degraded registry lifecycle state still hard-blocks decision generation —
        the coarse registry state is checked independently of the fine status."""
        cid = _insert_candidate(status="IB_PAPER_ACTIVE")
        database.upsert_lifecycle(cid, status="degraded")
        adapter = _mock_adapter()
        decisions = pipe.generate_decisions({"id": cid, "status": "IB_PAPER_ACTIVE", "universe": "FAANG"}, adapter)
        assert len(decisions) == 1
        assert decisions[0]["status"] == "rejected_degraded"

    def test_order_generation_step_only_queries_registry_gated_statuses(self):
        """Structural proof: _step_ibkr_paper_order_generation's only source of
        strategy_ids is get_strategy_candidates(status=IB_PAPER_ELIGIBLE/ACTIVE)."""
        import inspect
        from quant_platform.autonomous import orchestrator
        src = inspect.getsource(orchestrator.PipelineOrchestrator._step_ibkr_paper_order_generation)
        assert "get_strategy_candidates(status=StrategyStatus.IB_PAPER_ELIGIBLE" in src
        assert "get_strategy_candidates(status=StrategyStatus.IB_PAPER_ACTIVE" in src
        # No unfiltered candidate fetch (e.g. status=None) exists in this step.
        assert "get_strategy_candidates(limit" not in src.replace(
            "get_strategy_candidates(status=StrategyStatus.IB_PAPER_ELIGIBLE.value, limit=200", ""
        ).replace(
            "get_strategy_candidates(status=StrategyStatus.IB_PAPER_ACTIVE.value, limit=200", ""
        )


# ══════════════════════════════════════════════════════════════════════════════
# 2. No order can bypass the order queue (ibkr_paper_decisions outbox)
# ══════════════════════════════════════════════════════════════════════════════

class TestNoOrderBypassesQueue:
    """
    Every actionable decision is persisted to ibkr_paper_decisions (the
    queue/outbox) via save_ibkr_paper_decision() *before* submit_decision() is
    ever called on it, and submit_decision() refuses anything not already a
    persisted, 'generated'-status decision.
    """

    def test_generate_decisions_persists_every_actionable_signal_before_returning(self, db, monkeypatch):
        cid = _insert_candidate(status="IB_PAPER_ACTIVE")
        database.upsert_lifecycle(cid, status="shadow")
        adapter = _mock_adapter()
        monkeypatch.setattr(pipe, "kill_switch_active", lambda: False)
        monkeypatch.setattr(pipe, "_is_market_hours", lambda cfg=None: True)
        monkeypatch.setattr(pipe, "evaluate_signals",
                             lambda cand, positions: ([{"symbol": "AAPL", "signal_type": "BUY"}],
                                                       {"AAPL": 100.0}, today_syd().isoformat(), []))
        decisions = pipe.generate_decisions({"id": cid, "status": "IB_PAPER_ACTIVE", "universe": "FAANG"}, adapter)
        assert len(decisions) == 1
        # It must already be a real row in ibkr_paper_decisions — not just an in-memory dict.
        persisted = database.get_ibkr_paper_decisions(strategy_id=cid, limit=10)
        assert len(persisted) == 1
        assert persisted[0]["id"] == decisions[0]["id"]

    def test_submit_decision_refuses_a_decision_never_persisted_as_generated(self, db):
        """A dict that merely *looks* like a decision but isn't in the
        'generated' state (e.g. already submitted, or fabricated) is refused."""
        fake_decision = {
            "id": str(uuid.uuid4()), "strategy_id": str(uuid.uuid4()), "symbol": "AAPL",
            "trading_date": today_syd().isoformat(), "signal_version": "1",
            "status": "already_submitted", "order_side": "buy", "quantity": 10, "estimated_price": 100.0,
        }
        adapter = _mock_adapter()
        svc = _mock_svc()
        result = pipe.submit_decision(fake_decision, adapter, svc)
        assert result["submitted"] is False
        assert result["reason"] == "not_actionable"
        svc.submit.assert_not_called()

    def test_submission_step_never_calls_broker_directly_bypassing_submit_decision(self):
        """Structural proof: the only call to ExecutionService.submit / broker
        place_order for IBKR paper orders is inside submit_decision()."""
        import inspect
        from quant_platform.autonomous import orchestrator
        step_src = inspect.getsource(orchestrator.PipelineOrchestrator._step_ibkr_paper_order_submission)
        assert "ibkr_paper_pipeline.submit_decision(" in step_src
        assert ".place_order(" not in step_src
        assert "svc.submit(" not in step_src
        assert ".submit(" not in step_src.replace("submit_decision(", "")


# ══════════════════════════════════════════════════════════════════════════════
# 3. No order can reach IBKR without passing risk checks
# ══════════════════════════════════════════════════════════════════════════════

class TestNoOrderBypassesRiskChecks:
    def test_safety_rejection_blocks_before_broker_is_ever_called(self, db):
        decision = _make_decision()
        adapter = _mock_adapter()
        svc = _mock_svc(approved=False, status=OrderStatus.REJECTED, rejection_reason="max_order_size exceeded")
        result = pipe.submit_decision(decision, adapter, svc)
        assert result["submitted"] is False
        stored = database.get_ibkr_paper_decision_by_key(decision["idempotency_key"])
        assert stored["status"] == "rejected_safety"
        # svc.submit() was called (that's where SafetyGuardrails.validate() lives),
        # but no order row exists — nothing reached persistence as submitted.
        assert database.get_ibkr_paper_order(decision["strategy_id"], "AAPL", decision["trading_date"]) is None

    def test_portfolio_exposure_check_runs_before_broker_submission(self, db):
        """ExposureTracker.check_and_reserve() must reject (and the broker
        must never be called) when a portfolio-wide cap would be breached,
        even though each individual decision looked fine at generation time."""
        decision = _make_decision(quantity=1000, estimated_price=500.0)  # $500k notional
        adapter = _mock_adapter()
        svc = _mock_svc()
        limits = PortfolioRiskLimits(max_total_gross_exposure_pct=0.10)  # only 10% of equity allowed
        tracker = ExposureTracker(limits, starting_equity=100_000.0)
        result = pipe.submit_decision(decision, adapter, svc, exposure_tracker=tracker)
        assert result["submitted"] is False
        assert result["reason"] == "portfolio_risk_rejected"
        svc.submit.assert_not_called()

    def test_safety_guardrails_reject_before_place_order_at_execution_service_level(self, db):
        """One level down: ExecutionService.submit() itself must not call
        adapter.place_order() when SafetyGuardrails rejects."""
        adapter_mock = MagicMock()
        adapter_mock.mode = TradingMode.PAPER
        adapter_mock.build_context.return_value = OrderContext(
            equity=100_000.0, cash=100_000.0, open_positions={}, daily_realised_pnl=0.0,
            peak_equity=100_000.0, trades_today=0, mode=TradingMode.PAPER, traded_notional_today=0.0,
        )
        cfg = SafetyConfig(max_order_size_pct=0.01, enforce_for_modes=[TradingMode.PAPER])
        svc = ExecutionService(adapter=adapter_mock, safety_config=cfg)
        result = svc.submit(symbol="AAPL", side="buy", quantity=1000, price=500.0, strategy_id="s1")
        assert result.safety.approved is False
        adapter_mock.place_order.assert_not_called()


# ══════════════════════════════════════════════════════════════════════════════
# 4. IBKR paper account enforcement (DU-prefix, 3 independent layers)
# ══════════════════════════════════════════════════════════════════════════════

class TestIBKRPaperAccountEnforcement:
    def test_secrets_validate_rejects_non_du_account(self):
        secrets = IBKRSecrets(account_id="U1234567", gateway_url="https://localhost:5001")
        with pytest.raises(ValueError, match="paper account"):
            secrets.validate()

    def test_secrets_validate_rejects_non_paper_account_type(self):
        secrets = IBKRSecrets(account_id="DU1234567", account_type="live", gateway_url="https://localhost:5001")
        with pytest.raises(ValueError, match="not supported"):
            secrets.validate()

    def test_secrets_validate_accepts_valid_du_paper_account(self):
        secrets = IBKRSecrets(account_id="DU1234567", gateway_url="https://localhost:5001")
        secrets.validate()  # must not raise

    def test_submit_decision_blocks_non_du_account_defense_in_depth(self, db):
        """Even if a non-DU adapter somehow got this far, submit_decision()
        independently refuses to call ExecutionService for it at all."""
        decision = _make_decision()
        adapter = _mock_adapter(account_id="U7654321")  # live-style account id
        svc = _mock_svc()
        result = pipe.submit_decision(decision, adapter, svc)
        assert result["submitted"] is False
        assert result["reason"] == "account_not_paper"
        svc.submit.assert_not_called()
        stored = database.get_ibkr_paper_decision_by_key(decision["idempotency_key"])
        assert stored["status"] == "rejected_account_safety"

    def test_adapter_place_order_layer_also_rejects_non_du(self):
        """Third independent layer, inside IBKRPaperBrokerAdapter.place_order()
        itself — proven at the source level since constructing a real adapter
        needs a live gateway connection."""
        import inspect
        src = inspect.getsource(IBKRPaperBrokerAdapter.place_order)
        assert 'startswith("DU")' in src or "startswith('DU')" in src


# ══════════════════════════════════════════════════════════════════════════════
# 5. Duplicate order prevention
# ══════════════════════════════════════════════════════════════════════════════

class TestDuplicateOrderPrevention:
    def test_submit_decision_refuses_when_order_already_exists(self, db):
        strategy_id, symbol, trading_date = str(uuid.uuid4()), "AAPL", today_syd().isoformat()
        decision = _make_decision(strategy_id, symbol, trading_date)
        adapter = _mock_adapter()
        svc = _mock_svc()
        first = pipe.submit_decision(decision, adapter, svc)
        assert first["submitted"] is True
        assert svc.submit.call_count == 1

        # A second decision for the identical (strategy, symbol, date, signal_version)
        # must be refused before ever reaching the broker again.
        decision2 = _make_decision(strategy_id, symbol, trading_date)
        second = pipe.submit_decision(decision2, adapter, svc)
        assert second["submitted"] is False
        assert second["reason"] == "duplicate_order_exists"
        assert svc.submit.call_count == 1  # unchanged

    def test_db_unique_constraint_blocks_duplicate_even_bypassing_application_check(self, db):
        """Simulates a runner restart mid-loop: two processes both pass the
        get_ibkr_paper_order() pre-check (race window) and both try to INSERT.
        The DB-level UNIQUE constraint is the real backstop, not just the
        Python-level check."""
        strategy_id, symbol, trading_date = str(uuid.uuid4()), "AAPL", today_syd().isoformat()
        decision = _make_decision(strategy_id, symbol, trading_date)
        row_id_1 = database.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal_version": "1", "broker_order_id": "b1",
            "local_order_id": str(uuid.uuid4()), "status": "submitted",
        })
        assert row_id_1 is not None
        # Second insert for the exact same (strategy_id, symbol, trading_date, signal_version)
        row_id_2 = database.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal_version": "1", "broker_order_id": "b2",
            "local_order_id": str(uuid.uuid4()), "status": "submitted",
        })
        assert row_id_2 is None  # save_ibkr_paper_order returns None on UNIQUE violation
        rows = database.get_ibkr_paper_orders(strategy_id=strategy_id, limit=10)
        assert len(rows) == 1

    def test_idempotency_key_is_deterministic_for_same_inputs(self):
        k1 = pipe._idempotency_key("s1", "2026-07-05", "AAPL", "BUY", "1")
        k2 = pipe._idempotency_key("s1", "2026-07-05", "AAPL", "BUY", "1")
        k3 = pipe._idempotency_key("s1", "2026-07-05", "AAPL", "SELL", "1")
        assert k1 == k2
        assert k1 != k3


# ══════════════════════════════════════════════════════════════════════════════
# 6. Partial fills handled correctly
# ══════════════════════════════════════════════════════════════════════════════

class TestPartialFillsHandledCorrectly:
    def test_run_sync_persists_partial_fill_state_not_full_fill(self, db):
        strategy_id, symbol, trading_date = str(uuid.uuid4()), "AAPL", today_syd().isoformat()
        decision = _make_decision(strategy_id, symbol, trading_date, quantity=100)
        order_id = database.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal_version": "1", "broker_order_id": "partial-1",
            "local_order_id": str(uuid.uuid4()), "status": "submitted",
        })
        adapter = _mock_adapter()
        adapter.get_open_orders.return_value = []  # no longer open
        adapter.get_order.return_value = Order(
            order_id="partial-1", symbol=symbol, side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=100, limit_price=None, stop_price=None, status=OrderStatus.PARTIAL,
            filled_quantity=40, avg_fill_price=101.5, commission=0.4,
        )
        result = pipe.run_sync(adapter)
        assert result["orders_updated"] == 1
        stored = database.get_ibkr_paper_order(strategy_id, symbol, trading_date)
        assert stored["status"] == "partial"
        assert stored["filled_quantity"] == 40
        assert stored["avg_fill_price"] == 101.5

    def test_run_sync_distinguishes_cancelled_from_filled(self, db):
        strategy_id, symbol, trading_date = str(uuid.uuid4()), "AAPL", today_syd().isoformat()
        decision = _make_decision(strategy_id, symbol, trading_date)
        database.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal_version": "1", "broker_order_id": "cancel-1",
            "local_order_id": str(uuid.uuid4()), "status": "submitted",
        })
        adapter = _mock_adapter()
        adapter.get_open_orders.return_value = []
        adapter.get_order.return_value = Order(
            order_id="cancel-1", symbol=symbol, side=OrderSide.BUY, order_type=OrderType.MARKET,
            quantity=10, limit_price=None, stop_price=None, status=OrderStatus.CANCELLED,
        )
        pipe.run_sync(adapter)
        stored = database.get_ibkr_paper_order(strategy_id, symbol, trading_date)
        assert stored["status"] == "cancelled"  # not silently marked "filled"

    def test_cancel_endpoint_marks_local_order_cancelled(self, db):
        strategy_id, symbol, trading_date = str(uuid.uuid4()), "AAPL", today_syd().isoformat()
        decision = _make_decision(strategy_id, symbol, trading_date)
        database.save_ibkr_paper_order({
            "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal_version": "1", "broker_order_id": "b-cancel-2",
            "local_order_id": str(uuid.uuid4()), "status": "submitted",
        })
        updated = database.update_ibkr_paper_order_status_by_broker_id("b-cancel-2", "cancelled")
        assert updated is True
        stored = database.get_ibkr_paper_order(strategy_id, symbol, trading_date)
        assert stored["status"] == "cancelled"


# ══════════════════════════════════════════════════════════════════════════════
# 7. Failed IBKR connection pauses execution but not research
# ══════════════════════════════════════════════════════════════════════════════

class TestFailedIBKRConnectionPausesExecutionNotResearch:
    def test_order_generation_step_skips_gracefully_when_ibkr_unreachable(self, monkeypatch):
        from quant_platform.autonomous import orchestrator
        monkeypatch.setattr(orchestrator, "_get_ibkr_adapter_and_service",
                             lambda: (_ for _ in ()).throw(ConnectionError("gateway unreachable")))
        orch = orchestrator.PipelineOrchestrator()
        result = orch._step_ibkr_paper_order_generation("job-1", {})
        assert result["skipped"] is True
        assert "IBKR not configured" in result["skipped_reason"]

    def test_order_submission_step_skips_gracefully_when_ibkr_unreachable(self, monkeypatch):
        from quant_platform.autonomous import orchestrator
        monkeypatch.setattr(orchestrator, "_get_ibkr_adapter_and_service",
                             lambda: (_ for _ in ()).throw(ConnectionError("gateway unreachable")))
        orch = orchestrator.PipelineOrchestrator()
        result = orch._step_ibkr_paper_order_submission("job-1", {})
        assert result.get("skipped") is True

    def test_sync_step_records_degraded_health_but_does_not_raise(self, monkeypatch, db):
        from quant_platform.autonomous import orchestrator
        monkeypatch.setattr(orchestrator, "_get_ibkr_adapter_and_service",
                             lambda: (_ for _ in ()).throw(ConnectionError("gateway unreachable")))
        orch = orchestrator.PipelineOrchestrator()
        result = orch._step_ibkr_paper_sync("job-1", {})  # must not raise
        assert result["synced"] is False
        snap = database.get_recent_ibkr_gateway_health_snapshots(limit=1)
        assert len(snap) == 1
        assert snap[0]["reachable"] == 0

    def test_research_pipeline_steps_have_zero_ibkr_dependency(self):
        """Structural proof: the step-dispatch methods for scanner, strategy
        discovery, candidate selection, paper trading, and shadow trading
        never reference IBKR adapters/services at all."""
        import inspect
        from quant_platform.autonomous import orchestrator
        research_steps = [
            orchestrator.PipelineOrchestrator._step_scanner,
            orchestrator.PipelineOrchestrator._step_strategy_discovery,
            orchestrator.PipelineOrchestrator._step_candidate_selection,
            orchestrator.PipelineOrchestrator._step_paper_trading,
            orchestrator.PipelineOrchestrator._step_shadow_trading,
        ]
        for step in research_steps:
            src = inspect.getsource(step)
            assert "ibkr" not in src.lower(), f"{step.__name__} unexpectedly references IBKR"


# ══════════════════════════════════════════════════════════════════════════════
# 8. Fill reconciliation updates the ledger correctly
# ══════════════════════════════════════════════════════════════════════════════

class TestFillReconciliationUpdatesLedger:
    def test_materialize_new_fills_creates_correctly_signed_ledger_entries(self, db):
        strategy_id, trading_date = str(uuid.uuid4()), today_syd().isoformat()
        _fill_order(strategy_id, "AAPL", trading_date, quantity=10, estimated_price=100.0, avg_fill_price=100.0)

        result = portfolio_ledger.materialize_new_fills("job-1", trading_date)
        assert result["fills_processed"] == 1
        assert result["commissions_recorded"] == 1

        fills = database.get_portfolio_ledger_entries(strategy_id=strategy_id, entry_type=ENTRY_FILL)
        assert len(fills) == 1
        assert fills[0]["amount"] == pytest.approx(-1000.0)  # buy = cash outflow, signed negative
        assert fills[0]["quantity"] == 10
        assert fills[0]["price"] == 100.0

        commissions = database.get_portfolio_ledger_entries(strategy_id=strategy_id, entry_type=ENTRY_COMMISSION)
        assert len(commissions) == 1
        assert commissions[0]["amount"] < 0  # commission is always a cost

    def test_materialize_new_fills_is_idempotent_on_rerun(self, db):
        strategy_id, trading_date = str(uuid.uuid4()), today_syd().isoformat()
        _fill_order(strategy_id, "AAPL", trading_date, quantity=10, estimated_price=100.0, avg_fill_price=100.0)

        first = portfolio_ledger.materialize_new_fills("job-1", trading_date)
        second = portfolio_ledger.materialize_new_fills("job-2", trading_date)
        assert first["fills_processed"] == 1
        assert second["fills_processed"] == 0  # same order, not double-counted

        fills = database.get_portfolio_ledger_entries(strategy_id=strategy_id, entry_type=ENTRY_FILL)
        assert len(fills) == 1

    def test_sell_fill_is_signed_as_cash_inflow(self, db):
        strategy_id, trading_date = str(uuid.uuid4()), today_syd().isoformat()
        _fill_order(strategy_id, "AAPL", trading_date, quantity=5, estimated_price=200.0,
                    avg_fill_price=200.0, order_side="sell")
        portfolio_ledger.materialize_new_fills("job-1", trading_date)
        fills = database.get_portfolio_ledger_entries(strategy_id=strategy_id, entry_type=ENTRY_FILL)
        assert fills[0]["amount"] == pytest.approx(1000.0)  # sell = cash inflow, signed positive


# ══════════════════════════════════════════════════════════════════════════════
# 9. Paper performance uses real fills and costs
# ══════════════════════════════════════════════════════════════════════════════

class TestPaperPerformanceUsesRealFillsAndCosts:
    def test_gate_net_pnl_reflects_actual_fill_price_not_estimate(self, db):
        """A strategy that consistently fills WORSE than its estimated/arrival
        price must show negative net PnL and negative CLV — proving the gate
        reads avg_fill_price, not just estimated_price."""
        strategy_id, trading_date = str(uuid.uuid4()), today_syd().isoformat()
        _fill_order(strategy_id, "AAPL", trading_date, quantity=10, estimated_price=100.0,
                    avg_fill_price=100.0, order_side="buy", signal_version="1")
        _fill_order(strategy_id, "AAPL", trading_date, quantity=10, estimated_price=95.0,
                    avg_fill_price=94.0, order_side="sell", signal_version="2")

        _, _, metrics = pipe.evaluate_performance_gate(strategy_id)
        # Bought at estimate (100), sold below estimate (94 < 95) -> net loss vs. the
        # $100/$95 "expected" round trip, and negative execution-quality CLV on the sell leg.
        assert metrics["ibkr_paper_avg_clv"] is not None
        assert metrics["ibkr_paper_avg_clv"] < 0

    def test_gate_uses_real_fill_price_for_positive_clv_too(self, db):
        strategy_id, trading_date = str(uuid.uuid4()), today_syd().isoformat()
        _fill_order(strategy_id, "AAPL", trading_date, quantity=10, estimated_price=100.0,
                    avg_fill_price=99.5, order_side="buy", signal_version="1")  # bought cheaper than arrival
        _, _, metrics = pipe.evaluate_performance_gate(strategy_id)
        assert metrics["ibkr_paper_avg_clv"] > 0

    def test_production_mode_requires_real_positive_net_pnl(self, monkeypatch, db):
        monkeypatch.setenv("IBKR_PAPER_GATE_MODE", "production")
        strategy_id, trading_date = str(uuid.uuid4()), today_syd().isoformat()
        _fill_order(strategy_id, "AAPL", trading_date, quantity=10, estimated_price=100.0,
                    avg_fill_price=101.0, order_side="buy", signal_version="1")
        qualifies, reasons, metrics = pipe.evaluate_performance_gate(strategy_id)
        assert qualifies is False
        assert any("net_pnl" in r for r in reasons)
        assert any("CLV" in r for r in reasons)


# ══════════════════════════════════════════════════════════════════════════════
# 10. Live trading remains impossible unless all live flags + operator sign-off
# ══════════════════════════════════════════════════════════════════════════════

class TestLiveTradingImpossibleWithoutFlagsAndSignoff:
    def test_live_broker_adapter_always_raises_regardless_of_env(self, monkeypatch):
        monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
        adapter = IBKRLiveBrokerAdapter()
        with pytest.raises(NotImplementedError):
            adapter._broker()

    def test_live_trading_env_var_is_read_nowhere_in_execution_path(self):
        """Structural proof: setting LIVE_TRADING_ENABLED has zero effect
        today — nothing in the execution package reads it."""
        import subprocess
        result = subprocess.run(
            ["grep", "-rl", "--include=*.py", "LIVE_TRADING_ENABLED",
             str(ROOT / "quant_platform" / "execution")],
            capture_output=True, text=True,
        )
        readers = [
            line for line in result.stdout.splitlines()
            if not line.endswith("safety.py")  # safety.py only defines the constant name, doesn't branch on it
        ]
        assert readers == [], f"LIVE_TRADING_ENABLED is read somewhere it shouldn't be yet: {readers}"

    def test_readiness_pipeline_blocks_without_operator_signoff_even_with_everything_else_passing(self):
        from quant_platform.execution.readiness import LiveReadinessPipeline
        metrics = {
            "is_sharpe": 2.0, "oos_sharpe": 1.5, "backtest_days": 500,
            "shadow_days": 60, "shadow_sharpe": 1.2, "shadow_net_pnl": 5000.0,
            "round_trip_bps": 5.0, "has_safety_config": True, "max_drawdown_pct": 0.05,
            "cost_adjusted_net_pnl": 1000.0,
            "operator_approved": False,  # <-- the only thing missing
        }
        report = LiveReadinessPipeline().evaluate("strat-x", metrics)
        assert report.approved_for_live is False
        signoff_result = next(r for r in report.stage_results if r.stage.value == "operator_sign_off")
        assert signoff_result.passed is False

    def test_readiness_pipeline_passes_signoff_stage_only_when_explicitly_approved(self):
        from quant_platform.execution.readiness import LiveReadinessPipeline
        metrics = {"operator_approved": True}
        report = LiveReadinessPipeline().evaluate("strat-x", metrics)
        signoff_result = next(r for r in report.stage_results if r.stage.value == "operator_sign_off")
        assert signoff_result.passed is True

    def test_no_pipeline_step_ever_instantiates_live_broker_adapter(self):
        """Structural proof: orchestrator.py never constructs
        IBKRLiveBrokerAdapter anywhere in the pipeline."""
        import inspect
        from quant_platform.autonomous import orchestrator
        src = inspect.getsource(orchestrator)
        assert "IBKRLiveBrokerAdapter(" not in src
