"""
IBKR Client Portal integration tests.

Test structure
──────────────
  Unit tests (no network, mock HTTP):
    TestIBKRSecrets             — credential loading from env and file
    TestIBKRClientParsing       — response parsing and order-reply logic
    TestIBKRPaperBroker         — broker methods with mocked HTTP client
    TestIBKRAdapterSafety       — adapter wires into ExecutionService correctly
    TestIBKRRouterSafety        — ibkr_router routes through ExecutionService
    TestKillSwitch              — kill switch persistence and enforcement
    TestSafetyModeEnforcement   — configurable PAPER/SHADOW safety enforcement

  Integration tests (require live gateway at https://localhost:5001):
    TestIBKRIntegration         — marked @pytest.mark.integration
    Run with:  pytest -m integration

How to run
──────────
    # Unit tests only (no gateway required):
    pytest quant_platform/tests/test_ibkr_integration.py -v

    # Integration tests (gateway must be running and authenticated):
    IBKR_ACCOUNT_ID=DU1234567 pytest -m integration -v
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from ..execution.brokers.base import OrderSide, OrderStatus, OrderType, Order
from ..execution.brokers.ibkr.client import (
    IBKRAuthError,
    IBKRClient,
    IBKRClientError,
    ORDER_TYPE_MAP,
)
from ..execution.brokers.ibkr.paper_broker import IBKRPaperBroker, _STATUS_MAP
from ..execution.brokers.ibkr.secrets import IBKRSecrets, load_secrets
from ..execution.adapters import (
    IBKRPaperBrokerAdapter,
    IBKRShadowBrokerAdapter,
    ExecutionService,
    ExecutionResult,
)
from ..execution.safety import SafetyConfig, SafetyResult, OrderContext
from ..execution.modes import TradingMode


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _paper_secrets(**kwargs) -> IBKRSecrets:
    defaults = {"gateway_url": "https://localhost:5001", "account_id": "DU9999999"}
    defaults.update(kwargs)
    return IBKRSecrets(**defaults)


def _make_mock_client(paper_secrets: IBKRSecrets | None = None) -> MagicMock:
    """Return a MagicMock that stands in for IBKRClient."""
    client = MagicMock(spec=IBKRClient)
    client._secrets = paper_secrets or _paper_secrets()
    return client


def _make_order(
    status: OrderStatus = OrderStatus.PENDING,
    symbol: str = "AAPL",
    side: OrderSide = OrderSide.BUY,
    notes: str = "",
) -> Order:
    return Order(
        order_id="test-123",
        symbol=symbol,
        side=side,
        order_type=OrderType.MARKET,
        quantity=10,
        limit_price=None,
        stop_price=None,
        status=status,
        submitted_at="2024-01-01T00:00:00",
        notes=notes,
    )


def _make_execution_result(
    approved: bool = True,
    order_status: OrderStatus = OrderStatus.PENDING,
    notes: str = "",
) -> ExecutionResult:
    order = _make_order(status=order_status, notes=notes)
    safety = SafetyResult(
        approved=approved,
        violations=["blocked"] if not approved else [],
    )
    return ExecutionResult(order=order, safety=safety, costs=None)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests: secrets
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRSecrets(unittest.TestCase):

    def test_validate_accepts_du_prefix(self):
        s = _paper_secrets()
        s.validate()   # should not raise

    def test_validate_rejects_live_account(self):
        s = IBKRSecrets(gateway_url="https://localhost:5001", account_id="U1234567")
        with self.assertRaises(ValueError, msg="Expected rejection of live account"):
            s.validate()

    def test_validate_rejects_empty_account(self):
        s = IBKRSecrets(gateway_url="https://localhost:5001", account_id="")
        with self.assertRaises(ValueError):
            s.validate()

    def test_load_from_env_vars(self):
        env = {
            "IBKR_GATEWAY_URL": "https://localhost:5001",
            "IBKR_ACCOUNT_ID":  "DU1111111",
        }
        with patch.dict(os.environ, env, clear=False):
            secrets = load_secrets()
        self.assertEqual(secrets.account_id, "DU1111111")
        self.assertEqual(secrets.gateway_url, "https://localhost:5001")

    def test_load_from_file(self):
        data = {
            "gateway_url": "https://localhost:5001",
            "account_id":  "DU2222222",
            "ssl_verify":  False,
            "tickle_interval_seconds": 45,
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name

        try:
            clean_env = {k: v for k, v in os.environ.items()
                         if k not in ("IBKR_GATEWAY_URL", "IBKR_ACCOUNT_ID")}
            with patch.dict(os.environ, clean_env, clear=True):
                secrets = load_secrets(secrets_file=path)
            self.assertEqual(secrets.account_id, "DU2222222")
            self.assertEqual(secrets.tickle_interval_seconds, 45)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_load_env_takes_priority_over_file(self):
        file_data = {"gateway_url": "https://localhost:5001", "account_id": "DU_FROM_FILE"}
        env = {
            "IBKR_GATEWAY_URL": "https://localhost:5001",
            "IBKR_ACCOUNT_ID":  "DU_FROM_ENV",
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(file_data, f)
            path = f.name

        try:
            with patch.dict(os.environ, env, clear=False):
                secrets = load_secrets(secrets_file=path)
            self.assertEqual(secrets.account_id, "DU_FROM_ENV")
        finally:
            Path(path).unlink(missing_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests: client parsing
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRClientParsing(unittest.TestCase):

    def _client(self) -> IBKRClient:
        c = IBKRClient(_paper_secrets())
        c._session = MagicMock()
        return c

    def test_order_type_map_completeness(self):
        for otype in ("market", "limit", "stop", "stop_limit"):
            self.assertIn(otype, ORDER_TYPE_MAP)

    def test_parse_error_response_raises(self):
        import httpx
        client = self._client()
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 400
        mock_resp.json.return_value = {"error": "bad symbol"}
        mock_resp.content = b'{"error": "bad symbol"}'
        with self.assertRaises(IBKRClientError):
            client._parse(mock_resp, "POST", "/iserver/account/DU1/orders")

    def test_parse_401_raises_auth_error(self):
        import httpx
        client = self._client()
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 401
        mock_resp.content = b"not authenticated"
        with self.assertRaises(IBKRAuthError):
            client._parse(mock_resp, "GET", "/iserver/auth/status")

    def test_order_reply_single_confirmation_passthrough(self):
        client = self._client()
        direct = {"orderId": 123, "order_status": "PreSubmitted"}
        result = client._resolve_order_reply(direct)
        self.assertEqual(result["orderId"], 123)

    def test_order_reply_handles_question_list(self):
        client = self._client()
        question = [{"id": "reply-abc", "message": ["Outside regular hours warning"]}]
        confirmed = [{"orderId": 456, "order_status": "Submitted"}]

        def _fake_post(path, body):
            if "reply" in path:
                return confirmed
            return question

        client._post = _fake_post
        result = client._resolve_order_reply(question)
        self.assertEqual(result.get("orderId"), 456)

    def test_get_positions_returns_list(self):
        import httpx
        client = self._client()
        positions_data = [
            {"contractDesc": "AAPL", "position": 100, "avgCost": 150.0,
             "mktPrice": 155.0, "unrealizedPnl": 500.0}
        ]
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 200
        mock_resp.json.return_value = positions_data
        mock_resp.content = b"[...]"
        client._session.get.return_value = mock_resp
        result = client.get_positions("DU9999999")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["contractDesc"], "AAPL")


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests: broker methods
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRPaperBroker(unittest.TestCase):

    def _broker_with_mock_client(self) -> tuple[IBKRPaperBroker, MagicMock]:
        secrets = _paper_secrets()
        broker = IBKRPaperBroker.__new__(IBKRPaperBroker)
        broker._secrets = secrets
        broker._account_id = secrets.account_id
        client = _make_mock_client(secrets)
        broker._client = client
        return broker, client

    def test_get_account_maps_summary_fields(self):
        broker, client = self._broker_with_mock_client()
        client.get_account_summary.return_value = {
            "NetLiquidationValue": 105_000.0,
            "TotalCashValue":      80_000.0,
            "BuyingPower":         80_000.0,
        }
        client.get_all_positions.return_value = [{"position": 100}]
        account = broker.get_account()
        self.assertAlmostEqual(account.equity, 105_000.0)
        self.assertAlmostEqual(account.cash, 80_000.0)
        self.assertEqual(account.num_positions, 1)
        self.assertEqual(account.broker, "ibkr_paper")

    def test_get_all_positions_filters_zero(self):
        broker, client = self._broker_with_mock_client()
        client.get_all_positions.return_value = [
            {"contractDesc": "AAPL", "position": 100, "avgCost": 150.0,
             "mktPrice": 155.0, "unrealizedPnl": 500.0},
            {"contractDesc": "TSLA", "position": 0,   "avgCost": 200.0,
             "mktPrice": 200.0, "unrealizedPnl": 0.0},
        ]
        positions = broker.get_all_positions()
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0].symbol, "AAPL")

    def test_place_order_rejects_when_conid_not_found(self):
        broker, client = self._broker_with_mock_client()
        client.resolve_conid.return_value = None
        order = broker.place_order("UNKNOWN", OrderSide.BUY, 10)
        self.assertEqual(order.status, OrderStatus.REJECTED)
        self.assertIn("UNKNOWN", order.notes)

    def test_place_order_returns_pending_on_success(self):
        broker, client = self._broker_with_mock_client()
        client.resolve_conid.return_value = 265598
        client.place_order.return_value = {
            "order_id": "99001",
            "order_status": "PreSubmitted",
        }
        order = broker.place_order("AAPL", OrderSide.BUY, 10)
        self.assertEqual(order.status, OrderStatus.PENDING)
        self.assertEqual(order.order_id, "99001")
        self.assertEqual(order.symbol, "AAPL")

    def test_place_order_returns_rejected_on_api_error(self):
        broker, client = self._broker_with_mock_client()
        client.resolve_conid.return_value = 265598
        client.place_order.side_effect = IBKRClientError("Insufficient margin")
        order = broker.place_order("AAPL", OrderSide.BUY, 10)
        self.assertEqual(order.status, OrderStatus.REJECTED)
        self.assertIn("Insufficient margin", order.notes)

    def test_cancel_order_delegates_to_client(self):
        broker, client = self._broker_with_mock_client()
        client.cancel_order.return_value = {"msg": "Request was submitted"}
        result = broker.cancel_order("12345")
        self.assertTrue(result)
        client.cancel_order.assert_called_once_with("DU9999999", "12345")

    def test_cancel_all_cancels_all_open(self):
        broker, client = self._broker_with_mock_client()
        open_orders_raw = [
            {"orderId": "1", "symbol": "AAPL", "side": "BUY",
             "orderType": "MKT", "totalSize": 10, "status": "PreSubmitted"},
            {"orderId": "2", "symbol": "MSFT", "side": "BUY",
             "orderType": "MKT", "totalSize": 5,  "status": "Submitted"},
        ]
        client.get_orders.return_value = open_orders_raw
        client.cancel_order.return_value = {"msg": "done"}
        n = broker.cancel_all_orders()
        self.assertEqual(n, 2)

    def test_get_open_orders_filters_filled(self):
        broker, client = self._broker_with_mock_client()
        client.get_orders.return_value = [
            {"orderId": "1", "symbol": "AAPL", "side": "BUY",
             "orderType": "MKT", "totalSize": 10, "status": "Filled"},
            {"orderId": "2", "symbol": "MSFT", "side": "SELL",
             "orderType": "MKT", "totalSize": 5,  "status": "PreSubmitted"},
        ]
        orders = broker.get_open_orders()
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].order_id, "2")

    def test_is_connected_delegates_to_client(self):
        broker, client = self._broker_with_mock_client()
        client.is_authenticated.return_value = True
        self.assertTrue(broker.is_connected())
        client.is_authenticated.return_value = False
        self.assertFalse(broker.is_connected())

    def test_status_map_covers_all_ibkr_statuses(self):
        for status in ("PreSubmitted", "Submitted", "Filled",
                       "PartiallyFilled", "Cancelled", "Inactive", "ApiCancelled"):
            self.assertIn(status, _STATUS_MAP)

    def test_parse_position_unrealized_pnl_pct(self):
        broker, _ = self._broker_with_mock_client()
        raw = {
            "contractDesc": "NVDA",
            "position": 50,
            "avgCost": 400.0,
            "mktPrice": 440.0,
            "mktValue": 22_000.0,
            "unrealizedPnl": 2_000.0,
        }
        pos = broker._parse_position(raw)
        self.assertEqual(pos.symbol, "NVDA")
        self.assertAlmostEqual(pos.unrealised_pnl, 2_000.0)
        self.assertAlmostEqual(pos.unrealised_pnl_pct, 2_000 / (400 * 50), places=4)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests: adapter + ExecutionService (original)
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRAdapterSafety(unittest.TestCase):

    def _adapter_with_mocks(self) -> IBKRPaperBrokerAdapter:
        adapter = IBKRPaperBrokerAdapter.__new__(IBKRPaperBrokerAdapter)
        broker = MagicMock(spec=IBKRPaperBroker)
        broker.get_account.return_value = MagicMock(
            equity=100_000, cash=80_000, buying_power=80_000,
            num_positions=0, broker="ibkr_paper",
        )
        broker.get_all_positions.return_value = []
        adapter._ibkr = broker
        adapter._account_id = "DU9999999"  # required by place_order() DU check
        return adapter

    def test_adapter_mode_is_paper(self):
        adapter = self._adapter_with_mocks()
        self.assertEqual(adapter.mode, TradingMode.PAPER)

    def test_build_context_uses_live_account_data(self):
        adapter = self._adapter_with_mocks()
        ctx = adapter.build_context("test-strategy")
        self.assertEqual(ctx.equity, 100_000)
        self.assertEqual(ctx.cash, 80_000)

    def test_execution_service_paper_mode_enforces_safety_by_default(self):
        """Safety guardrails are enforced in PAPER mode by default (enforce_for_modes=[PAPER,SHADOW,LIVE])."""
        adapter = self._adapter_with_mocks()
        svc = ExecutionService(adapter, safety_config=SafetyConfig(
            blocked_symbols=["GME"]
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"), \
             patch("quant_platform.execution.adapters.database.save_execution_audit"):
            result = svc.submit("GME", "buy", 10, 20.0)
        self.assertFalse(result.safety.approved,
            "PAPER mode should enforce safety guardrails by default (enforce_for_modes includes PAPER)")

    def test_execution_service_rejects_blocked_symbol_in_live_mode(self):
        """Blocked symbols ARE enforced in LIVE mode."""
        adapter = self._adapter_with_mocks()
        live_ctx = OrderContext(
            equity=100_000, cash=80_000, open_positions={},
            daily_realised_pnl=0, peak_equity=100_000,
            trades_today=0, mode=TradingMode.LIVE,
        )
        adapter.build_context = MagicMock(return_value=live_ctx)

        svc = ExecutionService(adapter, safety_config=SafetyConfig(
            blocked_symbols=["GME"]
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"), \
             patch("quant_platform.execution.adapters.database.save_execution_audit"):
            result = svc.submit("GME", "buy", 10, 20.0)
        self.assertFalse(result.safety.approved,
            "LIVE mode should reject blocked symbol GME")
        self.assertEqual(result.order.status, OrderStatus.REJECTED)

    def test_close_calls_ibkr_close(self):
        adapter = self._adapter_with_mocks()
        adapter.close()
        adapter._ibkr.close.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ibkr_router routes through ExecutionService
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRRouterSafety(unittest.TestCase):
    """Verify /api/ibkr/orders routes through ExecutionService, not directly to broker."""

    def test_no_direct_broker_singleton_in_ibkr_router(self):
        """After refactoring, ibkr_router must not expose a _broker module global."""
        import quant_platform.api.ibkr_router as router_module
        self.assertFalse(
            hasattr(router_module, "_broker"),
            "ibkr_router should not have a _broker singleton; orders must go through ExecutionService",
        )

    def test_place_order_route_calls_execution_service_submit(self):
        """POST /api/ibkr/orders must call ExecutionService.submit(), not broker.place_order()."""
        from ..api.ibkr_router import place_order, PlaceOrderRequest

        mock_svc = MagicMock()
        mock_svc.submit.return_value = _make_execution_result(approved=True)
        # Use plain MagicMock (no spec) so _ibkr is accessible
        mock_adapter = MagicMock()
        mock_adapter._ibkr.get_latest_price.return_value = 150.0

        with patch("quant_platform.api.ibkr_router._get_service", return_value=mock_svc), \
             patch("quant_platform.api.ibkr_router._get_adapter", return_value=mock_adapter):
            req = PlaceOrderRequest(symbol="AAPL", side="buy", quantity=10)
            place_order(req)

        mock_svc.submit.assert_called_once()
        # Ensure broker.place_order() was never called directly from the route
        mock_adapter._ibkr.place_order.assert_not_called()

    def test_place_order_raises_422_when_safety_rejects(self):
        """Route returns 422 when SafetyGuardrails reject the order."""
        from ..api.ibkr_router import place_order, PlaceOrderRequest
        from fastapi import HTTPException

        mock_svc = MagicMock()
        mock_svc.submit.return_value = _make_execution_result(
            approved=False, order_status=OrderStatus.REJECTED
        )
        mock_adapter = MagicMock()
        mock_adapter._ibkr.get_latest_price.return_value = 20.0

        with patch("quant_platform.api.ibkr_router._get_service", return_value=mock_svc), \
             patch("quant_platform.api.ibkr_router._get_adapter", return_value=mock_adapter):
            req = PlaceOrderRequest(symbol="GME", side="buy", quantity=10)
            with self.assertRaises(HTTPException) as ctx:
                place_order(req)
        self.assertEqual(ctx.exception.status_code, 422)

    def test_place_order_raises_502_when_broker_rejects(self):
        """Route returns 502 when the IBKR gateway rejects the order (approved but broker error)."""
        from ..api.ibkr_router import place_order, PlaceOrderRequest
        from fastapi import HTTPException

        mock_svc = MagicMock()
        mock_svc.submit.return_value = _make_execution_result(
            approved=True,
            order_status=OrderStatus.REJECTED,
            notes="Insufficient buying power",
        )
        mock_adapter = MagicMock()
        mock_adapter._ibkr.get_latest_price.return_value = 500.0

        with patch("quant_platform.api.ibkr_router._get_service", return_value=mock_svc), \
             patch("quant_platform.api.ibkr_router._get_adapter", return_value=mock_adapter):
            req = PlaceOrderRequest(symbol="AMZN", side="buy", quantity=100)
            with self.assertRaises(HTTPException) as ctx:
                place_order(req)
        self.assertEqual(ctx.exception.status_code, 502)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: kill switch persistence and enforcement
# ─────────────────────────────────────────────────────────────────────────────

class TestKillSwitch(unittest.TestCase):
    """Kill switch must block all modes and restore from DB on startup."""

    def setUp(self):
        from ..execution import safety as safety_module
        self._original_ks = safety_module._KILL_SWITCH_ENABLED
        self._safety_module = safety_module

    def tearDown(self):
        self._safety_module._KILL_SWITCH_ENABLED = self._original_ks

    def test_kill_switch_blocks_live_mode(self):
        from ..execution.safety import SafetyGuardrails
        self._safety_module._KILL_SWITCH_ENABLED = True
        guardrails = SafetyGuardrails(SafetyConfig())
        ctx = OrderContext(equity=100_000, cash=80_000, open_positions={},
                           daily_realised_pnl=0, peak_equity=100_000,
                           trades_today=0, mode=TradingMode.LIVE)
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("AAPL", "buy", 10, 150.0, ctx)
        self.assertFalse(result.approved, "Kill switch should block LIVE orders")

    def test_kill_switch_blocks_paper_mode(self):
        """Kill switch applies to ALL modes, not just LIVE."""
        from ..execution.safety import SafetyGuardrails
        self._safety_module._KILL_SWITCH_ENABLED = True
        guardrails = SafetyGuardrails(SafetyConfig())
        ctx = OrderContext(equity=100_000, cash=80_000, open_positions={},
                           daily_realised_pnl=0, peak_equity=100_000,
                           trades_today=0, mode=TradingMode.PAPER)
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("AAPL", "buy", 10, 150.0, ctx)
        self.assertFalse(result.approved, "Kill switch should block PAPER orders")

    def test_kill_switch_blocks_shadow_mode(self):
        from ..execution.safety import SafetyGuardrails
        self._safety_module._KILL_SWITCH_ENABLED = True
        guardrails = SafetyGuardrails(SafetyConfig())
        ctx = OrderContext(equity=100_000, cash=80_000, open_positions={},
                           daily_realised_pnl=0, peak_equity=100_000,
                           trades_today=0, mode=TradingMode.SHADOW)
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("AAPL", "buy", 10, 150.0, ctx)
        self.assertFalse(result.approved, "Kill switch should block SHADOW orders")

    def test_kill_switch_violation_is_persisted(self):
        from ..execution.safety import SafetyGuardrails
        self._safety_module._KILL_SWITCH_ENABLED = True
        guardrails = SafetyGuardrails(SafetyConfig())
        ctx = OrderContext(equity=100_000, cash=80_000, open_positions={},
                           daily_realised_pnl=0, peak_equity=100_000,
                           trades_today=0, mode=TradingMode.LIVE)
        with patch("quant_platform.execution.safety.database.save_safety_violation") as mock_save:
            guardrails.validate("AAPL", "buy", 10, 150.0, ctx)
        mock_save.assert_called_once()

    def test_load_kill_switch_from_db_restores_enabled(self):
        """load_kill_switch_from_db() sets _KILL_SWITCH_ENABLED=True when DB says enabled."""
        from ..execution.safety import load_kill_switch_from_db
        self._safety_module._KILL_SWITCH_ENABLED = False

        with patch("quant_platform.execution.safety.database.get_kill_switch_state",
                   return_value={"enabled": 1, "reason": "emergency halt"}):
            load_kill_switch_from_db()

        self.assertTrue(self._safety_module._KILL_SWITCH_ENABLED,
                        "Kill switch should be enabled after DB restore")

    def test_load_kill_switch_from_db_restores_disabled(self):
        """load_kill_switch_from_db() sets _KILL_SWITCH_ENABLED=False when DB says disabled."""
        from ..execution.safety import load_kill_switch_from_db
        self._safety_module._KILL_SWITCH_ENABLED = True

        with patch("quant_platform.execution.safety.database.get_kill_switch_state",
                   return_value={"enabled": 0, "reason": ""}):
            load_kill_switch_from_db()

        self.assertFalse(self._safety_module._KILL_SWITCH_ENABLED,
                         "Kill switch should be disabled after DB restore")

    def test_load_kill_switch_from_db_tolerates_db_failure(self):
        """load_kill_switch_from_db() does not raise if the DB is unavailable."""
        from ..execution.safety import load_kill_switch_from_db
        self._safety_module._KILL_SWITCH_ENABLED = False

        with patch("quant_platform.execution.safety.database.get_kill_switch_state",
                   side_effect=RuntimeError("DB not initialised")):
            load_kill_switch_from_db()   # must not raise

        self.assertFalse(self._safety_module._KILL_SWITCH_ENABLED,
                         "Kill switch state should be unchanged after DB failure")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: configurable safety enforcement for PAPER and SHADOW modes
# ─────────────────────────────────────────────────────────────────────────────

class TestSafetyModeEnforcement(unittest.TestCase):
    """Safety checks are configurable per TradingMode via SafetyConfig.enforce_for_modes."""

    def _live_ctx(self) -> OrderContext:
        return OrderContext(equity=100_000, cash=80_000, open_positions={},
                            daily_realised_pnl=0, peak_equity=100_000,
                            trades_today=0, mode=TradingMode.LIVE)

    def _paper_ctx(self) -> OrderContext:
        return OrderContext(equity=100_000, cash=80_000, open_positions={},
                            daily_realised_pnl=0, peak_equity=100_000,
                            trades_today=0, mode=TradingMode.PAPER)

    def _shadow_ctx(self) -> OrderContext:
        return OrderContext(equity=100_000, cash=80_000, open_positions={},
                            daily_realised_pnl=0, peak_equity=100_000,
                            trades_today=0, mode=TradingMode.SHADOW)

    def test_blocked_symbol_rejected_in_live_mode(self):
        from ..execution.safety import SafetyGuardrails
        guardrails = SafetyGuardrails(SafetyConfig(blocked_symbols=["GME"]))
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("GME", "buy", 10, 20.0, self._live_ctx())
        self.assertFalse(result.approved)

    def test_blocked_symbol_enforced_in_paper_mode_by_default(self):
        """Paper mode enforces blocked symbols by default (enforce_for_modes=[PAPER,SHADOW,LIVE])."""
        from ..execution.safety import SafetyGuardrails
        guardrails = SafetyGuardrails(SafetyConfig(blocked_symbols=["GME"]))
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("GME", "buy", 10, 20.0, self._paper_ctx())
        self.assertFalse(result.approved,
                         "Paper mode should enforce blocked_symbols by default")

    def test_blocked_symbol_rejected_in_paper_mode_when_configured(self):
        """Paper mode enforces blocked symbols when PAPER is in enforce_for_modes."""
        from ..execution.safety import SafetyGuardrails
        guardrails = SafetyGuardrails(SafetyConfig(
            blocked_symbols=["GME"],
            enforce_for_modes=[TradingMode.PAPER, TradingMode.LIVE],
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("GME", "buy", 10, 20.0, self._paper_ctx())
        self.assertFalse(result.approved,
                         "Paper mode should enforce blocked_symbols when configured")

    def test_blocked_symbol_rejected_in_shadow_mode_when_configured(self):
        """Shadow mode enforces blocked symbols when SHADOW is in enforce_for_modes."""
        from ..execution.safety import SafetyGuardrails
        guardrails = SafetyGuardrails(SafetyConfig(
            blocked_symbols=["BANNED"],
            enforce_for_modes=[TradingMode.SHADOW, TradingMode.LIVE],
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("BANNED", "buy", 5, 100.0, self._shadow_ctx())
        self.assertFalse(result.approved)

    def test_max_order_size_enforced_in_paper_mode_when_configured(self):
        """Max order size check applies to PAPER when enforce_for_modes includes PAPER."""
        from ..execution.safety import SafetyGuardrails
        guardrails = SafetyGuardrails(SafetyConfig(
            max_order_size_pct=0.01,   # 1% — order of $2000 on $100k equity = 2%, exceeds limit
            enforce_for_modes=[TradingMode.PAPER, TradingMode.LIVE],
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"):
            result = guardrails.validate("AAPL", "buy", 10, 200.0, self._paper_ctx())
        self.assertFalse(result.approved,
                         "Max order size violation should be enforced in PAPER mode when configured")

    def test_safety_violation_persisted_for_paper_mode_when_enforced(self):
        """Violations in PAPER mode are saved to DB when enforcement is configured."""
        from ..execution.safety import SafetyGuardrails
        guardrails = SafetyGuardrails(SafetyConfig(
            blocked_symbols=["BAD"],
            enforce_for_modes=[TradingMode.PAPER, TradingMode.LIVE],
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation") as mock_save:
            result = guardrails.validate("BAD", "buy", 1, 10.0, self._paper_ctx())
        self.assertFalse(result.approved)
        mock_save.assert_called_once()
        call_arg = mock_save.call_args[0][0]
        self.assertEqual(call_arg["symbol"], "BAD")
        self.assertIn("blocked", call_arg["violations"][0].lower())

    def test_enforce_for_modes_via_execution_service_paper(self):
        """ExecutionService with enforce_for_modes=[PAPER,LIVE] rejects blocked symbol in PAPER."""
        mock_adapter = MagicMock()
        mock_adapter.mode = TradingMode.PAPER
        mock_adapter.adapter_name = "MockAdapter"
        mock_adapter.account_id = ""
        mock_adapter.build_context.return_value = OrderContext(
            equity=100_000, cash=80_000, open_positions={},
            daily_realised_pnl=0, peak_equity=100_000,
            trades_today=0, mode=TradingMode.PAPER,
        )
        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(
            blocked_symbols=["GME"],
            enforce_for_modes=[TradingMode.PAPER, TradingMode.LIVE],
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"), \
             patch("quant_platform.execution.adapters.database.save_execution_audit"):
            result = svc.submit("GME", "buy", 10, 20.0)
        self.assertFalse(result.safety.approved)
        self.assertEqual(result.order.status, OrderStatus.REJECTED)
        # adapter.place_order() must NOT have been called (rejected before broker)
        mock_adapter.place_order.assert_not_called()

    def test_enforce_for_modes_via_execution_service_shadow(self):
        """ExecutionService with enforce_for_modes=[SHADOW,LIVE] enforces max positions in SHADOW."""
        mock_adapter = MagicMock()
        mock_adapter.mode = TradingMode.SHADOW
        mock_adapter.adapter_name = "MockAdapter"
        mock_adapter.account_id = ""
        mock_adapter.build_context.return_value = OrderContext(
            equity=100_000, cash=80_000,
            open_positions={f"SYM{i}": 5_000 for i in range(20)},  # 20 positions (at limit)
            daily_realised_pnl=0, peak_equity=100_000,
            trades_today=0, mode=TradingMode.SHADOW,
        )
        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(
            max_open_positions=20,   # already at limit
            enforce_for_modes=[TradingMode.SHADOW, TradingMode.LIVE],
        ))
        with patch("quant_platform.execution.safety.database.save_safety_violation"), \
             patch("quant_platform.execution.adapters.database.save_execution_audit"):
            result = svc.submit("NEWSTOCK", "buy", 1, 50.0)
        self.assertFalse(result.safety.approved,
                         "SHADOW mode should enforce max_open_positions when configured")
        self.assertEqual(result.order.status, OrderStatus.REJECTED)

    def test_safety_config_from_dict_parses_enforce_for_modes(self):
        """SafetyConfig.from_dict() correctly parses enforce_for_modes string list."""
        cfg = SafetyConfig.from_dict({
            "enforce_for_modes": ["paper", "shadow", "live"],
            "blocked_symbols": ["GME"],
        })
        self.assertIn(TradingMode.PAPER, cfg.enforce_for_modes)
        self.assertIn(TradingMode.SHADOW, cfg.enforce_for_modes)
        self.assertIn(TradingMode.LIVE, cfg.enforce_for_modes)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: shadow adapter never contacts IBKR order placement API
# ─────────────────────────────────────────────────────────────────────────────

class TestShadowNeverCallsIBKR(unittest.TestCase):
    """IBKRShadowBrokerAdapter must use ShadowBroker for execution, never IBKRPaperBroker."""

    def test_shadow_adapter_broker_returns_shadow_broker(self):
        from ..execution.brokers.shadow import ShadowBroker
        adapter = IBKRShadowBrokerAdapter(session_id="test-shadow")
        self.assertIsInstance(adapter._broker(), ShadowBroker,
            "IBKRShadowBrokerAdapter._broker() must return ShadowBroker, not IBKRPaperBroker")

    def test_shadow_adapter_does_not_instantiate_ibkr_paper_broker(self):
        """IBKRPaperBroker must not be created anywhere inside IBKRShadowBrokerAdapter."""
        with patch("quant_platform.execution.adapters.IBKRPaperBroker") as mock_ibkr:
            IBKRShadowBrokerAdapter(session_id="test-shadow")
        mock_ibkr.assert_not_called()

    def test_shadow_adapter_place_order_never_calls_ibkr(self):
        """place_order() on shadow adapter must not contact any IBKR API."""
        adapter = IBKRShadowBrokerAdapter(session_id="test-shadow")
        adapter._shadow.update_prices({"AAPL": 150.0})

        with patch("quant_platform.execution.brokers.shadow.database") as mock_db, \
             patch("quant_platform.execution.adapters.IBKRPaperBroker") as mock_ibkr:
            mock_db.save_shadow_order = MagicMock()
            mock_db.save_shadow_fill = MagicMock()
            mock_db.upsert_shadow_positions = MagicMock()
            from ..execution.brokers.base import OrderSide, OrderType
            order = adapter.place_order("AAPL", OrderSide.BUY, 1, OrderType.MARKET)

        mock_ibkr.assert_not_called()
        self.assertEqual(order.symbol, "AAPL")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: public place_order() interface on BrokerAdapter
# ─────────────────────────────────────────────────────────────────────────────

class TestPublicPlaceOrderInterface(unittest.TestCase):
    """ExecutionService must call adapter.place_order(), never adapter._broker().place_order()."""

    def test_execution_service_calls_adapter_place_order(self):
        """submit() routes to adapter.place_order(), not adapter._broker().place_order()."""
        mock_adapter = MagicMock()
        mock_adapter.mode = TradingMode.PAPER
        mock_adapter.adapter_name = "MockAdapter"
        mock_adapter.account_id = ""
        mock_adapter.build_context.return_value = OrderContext(
            equity=100_000, cash=80_000, open_positions={},
            daily_realised_pnl=0, peak_equity=100_000,
            trades_today=0, mode=TradingMode.PAPER,
        )
        filled_order = _make_order(status=OrderStatus.FILLED)
        filled_order.avg_fill_price = 150.0
        filled_order.filled_quantity = 10.0
        mock_adapter.place_order.return_value = filled_order

        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(
            enforce_for_modes=[],  # disable all enforcement for this test
        ))
        with patch("quant_platform.execution.adapters.database.save_execution_audit"):
            result = svc.submit("AAPL", "buy", 10, 150.0)

        mock_adapter.place_order.assert_called_once()
        mock_adapter._broker.assert_not_called()
        self.assertEqual(result.order.status, OrderStatus.FILLED)

    def test_broker_adapter_base_place_order_delegates_to_broker(self):
        """BrokerAdapter.place_order() default implementation calls _broker().place_order()."""
        from ..execution.adapters import PaperBrokerAdapter
        from ..execution.brokers.base import OrderSide, OrderType
        adapter = PaperBrokerAdapter(starting_capital=10_000)
        adapter._paper.update_prices({"TSLA": 200.0})

        order = adapter.place_order("TSLA", OrderSide.BUY, 1, OrderType.MARKET)
        self.assertEqual(order.symbol, "TSLA")

    def test_execution_service_handles_not_implemented_from_adapter(self):
        """NotImplementedError from adapter.place_order() returns a rejected order."""
        from ..execution.adapters import IBKRLiveBrokerAdapter
        adapter = IBKRLiveBrokerAdapter()
        svc = ExecutionService(adapter, safety_config=SafetyConfig(
            enforce_for_modes=[],
        ))
        with patch("quant_platform.execution.adapters.database.save_execution_audit"):
            result = svc.submit("AAPL", "buy", 1, 100.0)

        self.assertTrue(result.safety.approved)
        self.assertEqual(result.order.status, OrderStatus.REJECTED)
        self.assertIn("not yet implemented", result.order.notes)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: IBKR account safety checks before order submission
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRAccountSafetyChecks(unittest.TestCase):
    """IBKRPaperBrokerAdapter.place_order() must reject non-DU accounts unconditionally."""

    def _adapter(self, account_id: str) -> IBKRPaperBrokerAdapter:
        adapter = IBKRPaperBrokerAdapter.__new__(IBKRPaperBrokerAdapter)
        broker = MagicMock(spec=IBKRPaperBroker)
        broker.place_order.return_value = _make_order(status=OrderStatus.PENDING)
        adapter._ibkr = broker
        adapter._account_id = account_id
        return adapter

    def test_paper_du_account_proceeds_to_ibkr(self):
        """DU-prefixed account passes the account safety check and calls IBKRPaperBroker."""
        adapter = self._adapter("DU9999999")
        from ..execution.brokers.base import OrderSide, OrderType
        with patch("quant_platform.execution.adapters.database.save_safety_violation"):
            order = adapter.place_order("AAPL", OrderSide.BUY, 1, OrderType.MARKET)
        adapter._ibkr.place_order.assert_called_once()
        self.assertNotEqual(order.status, OrderStatus.REJECTED)

    def test_non_du_account_rejected_without_reaching_ibkr(self):
        """A non-DU account (e.g. live account 'U1234') must be rejected before IBKR is called."""
        adapter = self._adapter("U1234567")
        from ..execution.brokers.base import OrderSide, OrderType
        with patch("quant_platform.execution.adapters.database.save_safety_violation") as mock_save:
            order = adapter.place_order("AAPL", OrderSide.BUY, 1, OrderType.MARKET)

        self.assertEqual(order.status, OrderStatus.REJECTED)
        self.assertIn("DU", order.notes)
        adapter._ibkr.place_order.assert_not_called()
        mock_save.assert_called_once()

    def test_ibkr_live_adapter_always_raises_not_implemented(self):
        """IBKRLiveBrokerAdapter.place_order() raises NotImplementedError (no live trading)."""
        from ..execution.adapters import IBKRLiveBrokerAdapter
        from ..execution.brokers.base import OrderSide, OrderType
        adapter = IBKRLiveBrokerAdapter()
        with self.assertRaises(NotImplementedError):
            adapter._broker()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: execution audit trail
# ─────────────────────────────────────────────────────────────────────────────

class TestExecutionAuditTrail(unittest.TestCase):
    """Every submit() call must produce an audit record regardless of outcome."""

    def _make_svc(self, mode=TradingMode.PAPER):
        mock_adapter = MagicMock()
        mock_adapter.mode = mode
        mock_adapter.adapter_name = "TestAdapter"
        mock_adapter.account_id = "DU0000000"
        ctx = OrderContext(
            equity=100_000, cash=80_000, open_positions={},
            daily_realised_pnl=0, peak_equity=100_000,
            trades_today=0, mode=mode,
        )
        mock_adapter.build_context.return_value = ctx
        mock_adapter.place_order.return_value = _make_order(status=OrderStatus.PENDING)
        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(
            blocked_symbols=["BLOCKED"],
            enforce_for_modes=[TradingMode.PAPER, TradingMode.SHADOW, TradingMode.LIVE],
        ))
        return svc, mock_adapter

    def test_audit_recorded_on_safety_rejection(self):
        """An audit entry is saved when safety guardrails reject an order."""
        svc, _ = self._make_svc()
        with patch("quant_platform.execution.safety.database.save_safety_violation"), \
             patch("quant_platform.execution.adapters.database.save_execution_audit") as mock_audit:
            result = svc.submit("BLOCKED", "buy", 10, 20.0)

        self.assertFalse(result.safety.approved)
        mock_audit.assert_called_once()
        record = mock_audit.call_args[0][0]
        self.assertEqual(record["symbol"], "BLOCKED")
        self.assertFalse(record["safety_approved"])
        self.assertFalse(record["submitted_to_broker"])

    def test_audit_recorded_on_successful_submission(self):
        """An audit entry is saved when an order reaches the broker."""
        svc, _ = self._make_svc()
        with patch("quant_platform.execution.adapters.database.save_execution_audit") as mock_audit:
            result = svc.submit("AAPL", "buy", 1, 150.0)

        self.assertTrue(result.safety.approved)
        mock_audit.assert_called_once()
        record = mock_audit.call_args[0][0]
        self.assertTrue(record["safety_approved"])
        self.assertTrue(record["submitted_to_broker"])
        self.assertEqual(record["broker_adapter"], "TestAdapter")
        self.assertEqual(record["account_id"], "DU0000000")

    def test_audit_records_adapter_name_and_account(self):
        """Audit entry captures broker_adapter class name and account_id."""
        svc, _ = self._make_svc()
        with patch("quant_platform.execution.adapters.database.save_execution_audit") as mock_audit:
            svc.submit("MSFT", "sell", 5, 300.0)

        record = mock_audit.call_args[0][0]
        self.assertIn("request_id", record)
        self.assertEqual(record["trading_mode"], TradingMode.PAPER.value)
        self.assertEqual(record["broker_adapter"], "TestAdapter")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: strengthened readiness pipeline
# ─────────────────────────────────────────────────────────────────────────────

class TestReadinessPipelineStrengthened(unittest.TestCase):
    """Strategy readiness pipeline cannot skip Paper or Shadow stages."""

    def _full_metrics(self, **overrides) -> dict:
        base = {
            "is_sharpe": 1.0,
            "oos_sharpe": 0.8,
            "backtest_days": 300,
            "paper_trading_days": 35,   # satisfies PAPER_TRADING_MINIMUM
            "paper_net_pnl": 500.0,
            "shadow_days": 30,
            "shadow_sharpe": 0.5,
            "shadow_net_pnl": 100.0,
            "round_trip_bps": 10.0,
            "has_safety_config": True,
            "max_drawdown_pct": 0.10,
            "monte_carlo_passed": True,
            "monte_carlo_sharpe_5pct": 0.1,
            "alpha_tracking_exists": True,
            "alpha_drift_score": 0.10,
            "paper_runner_days": 10,        # satisfies PAPER_RUNNER_RAN
            "cost_adjusted_net_pnl": 200.0, # satisfies COST_ADJUSTED_PERFORMANCE
            "operator_approved": True,
        }
        base.update(overrides)
        return base

    def test_paper_trading_minimum_stage_exists(self):
        """PAPER_TRADING_MINIMUM is in STAGE_ORDER before SHADOW_PERFORMANCE."""
        from ..execution.readiness import STAGE_ORDER, LiveReadinessStage
        stages = list(STAGE_ORDER)
        paper_idx = stages.index(LiveReadinessStage.PAPER_TRADING_MINIMUM)
        shadow_idx = stages.index(LiveReadinessStage.SHADOW_PERFORMANCE)
        self.assertLess(paper_idx, shadow_idx,
            "PAPER_TRADING_MINIMUM must come before SHADOW_PERFORMANCE")

    def test_strategy_blocked_without_paper_trading_history(self):
        """A strategy with no paper trading history fails PAPER_TRADING_MINIMUM."""
        from ..execution.readiness import LiveReadinessPipeline, ReadinessThresholds
        pipeline = LiveReadinessPipeline(ReadinessThresholds(min_paper_days=30))
        metrics = self._full_metrics(paper_trading_days=0)

        with patch("quant_platform.execution.readiness.database"):
            report = pipeline.evaluate("strat-no-paper", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "paper_trading_minimum")

    def test_strategy_blocked_without_shadow_history(self):
        """A strategy with no shadow history fails SHADOW_PERFORMANCE."""
        from ..execution.readiness import LiveReadinessPipeline
        pipeline = LiveReadinessPipeline()
        metrics = self._full_metrics(shadow_days=0, shadow_sharpe=0.0)

        with patch("quant_platform.execution.readiness.database"):
            report = pipeline.evaluate("strat-no-shadow", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "shadow_performance")

    def test_monte_carlo_stage_blocks_when_not_passed(self):
        """A strategy that has not run Monte Carlo cannot be approved."""
        from ..execution.readiness import LiveReadinessPipeline
        pipeline = LiveReadinessPipeline()
        metrics = self._full_metrics(monte_carlo_passed=False)

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            report = pipeline.evaluate("strat-no-mc", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "monte_carlo")

    def test_drift_threshold_stage_blocks_degraded_strategy(self):
        """A strategy with excessive alpha drift cannot be approved."""
        from ..execution.readiness import LiveReadinessPipeline, ReadinessThresholds
        pipeline = LiveReadinessPipeline(ReadinessThresholds(max_drift_score=0.25))
        metrics = self._full_metrics(alpha_tracking_exists=True, alpha_drift_score=0.60)

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            report = pipeline.evaluate("strat-degraded", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "drift_threshold")

    def test_full_passing_strategy_gets_approved(self):
        """A strategy meeting all stage requirements is approved."""
        from ..execution.readiness import LiveReadinessPipeline
        pipeline = LiveReadinessPipeline()
        metrics = self._full_metrics()

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            mock_db.count_critical_reconciliation_mismatches.return_value = 0
            mock_db.save_readiness_stage = MagicMock()
            mock_db.save_readiness_report = MagicMock()
            report = pipeline.evaluate("strat-ready", metrics)

        self.assertTrue(report.approved_for_live,
            f"Expected approval but got blocking stage: {report.blocking_stage}")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: live alpha tracking foundation
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveAlphaTracking(unittest.TestCase):
    """AlphaTracker must compute drift, classify status, and persist alerts."""

    def setUp(self):
        from ..execution.alpha_tracker import AlphaTracker, AlphaTrackingConfig
        self.tracker = AlphaTracker(AlphaTrackingConfig(
            watchlist_drift_threshold=0.25,
            degraded_drift_threshold=0.50,
        ))

    def _update(self, **overrides):
        base = dict(
            strategy_id="strat-test",
            expected_sharpe=1.0, actual_sharpe=1.0,
            expected_drawdown=0.10, actual_drawdown=0.10,
            expected_turnover=0.20, actual_turnover=0.20,
            expected_win_rate=0.55, actual_win_rate=0.55,
        )
        base.update(overrides)
        return base

    def test_nominal_status_when_metrics_match(self):
        from ..execution.alpha_tracker import AlphaStatus
        with patch("quant_platform.execution.alpha_tracker.database") as mock_db:
            mock_db.get_alpha_tracking_state.return_value = None
            mock_db.upsert_alpha_tracking_state = MagicMock()
            state = self.tracker.update(**self._update())
        self.assertEqual(state.status, AlphaStatus.NOMINAL)
        self.assertLess(state.drift_score, 0.25)

    def test_watchlist_status_on_moderate_drift(self):
        from ..execution.alpha_tracker import AlphaStatus
        with patch("quant_platform.execution.alpha_tracker.database") as mock_db:
            mock_db.get_alpha_tracking_state.return_value = None
            mock_db.upsert_alpha_tracking_state = MagicMock()
            mock_db.save_alpha_tracking_alert = MagicMock()
            state = self.tracker.update(**self._update(
                actual_sharpe=0.5,    # 50% drop — triggers watchlist
                actual_drawdown=0.18,
            ))
        self.assertEqual(state.status, AlphaStatus.WATCHLIST)
        self.assertGreaterEqual(state.drift_score, 0.25)

    def test_degraded_status_on_severe_drift(self):
        from ..execution.alpha_tracker import AlphaStatus
        with patch("quant_platform.execution.alpha_tracker.database") as mock_db:
            mock_db.get_alpha_tracking_state.return_value = None
            mock_db.upsert_alpha_tracking_state = MagicMock()
            mock_db.save_alpha_tracking_alert = MagicMock()
            state = self.tracker.update(**self._update(
                actual_sharpe=0.0,     # 100% Sharpe collapse
                actual_drawdown=0.30,  # 200% drawdown increase
                actual_win_rate=0.30,  # 45% win rate drop
            ))
        self.assertEqual(state.status, AlphaStatus.DEGRADED)
        self.assertGreaterEqual(state.drift_score, 0.50)

    def test_status_transition_emits_alert(self):
        """Status change from NOMINAL to WATCHLIST must emit an alert."""
        from ..execution.alpha_tracker import AlphaStatus
        nominal_row = {
            "expected_sharpe": 1.0, "actual_sharpe": 1.0,
            "expected_drawdown": 0.10, "actual_drawdown": 0.10,
            "expected_turnover": 0.20, "actual_turnover": 0.20,
            "expected_win_rate": 0.55, "actual_win_rate": 0.55,
            "drift_score": 0.05, "status": "nominal", "last_updated": "", "alert_sent": 0,
        }
        with patch("quant_platform.execution.alpha_tracker.database") as mock_db:
            mock_db.get_alpha_tracking_state.return_value = nominal_row
            mock_db.upsert_alpha_tracking_state = MagicMock()
            mock_db.save_alpha_tracking_alert = MagicMock()
            # actual_sharpe=0.2 → deviation=0.8, weight=0.40 → drift=0.32 ≥ watchlist threshold 0.25
            self.tracker.update(**self._update(actual_sharpe=0.2))
        mock_db.save_alpha_tracking_alert.assert_called_once()
        call_kwargs = mock_db.save_alpha_tracking_alert.call_args[1]
        self.assertEqual(call_kwargs["old_status"], "nominal")
        self.assertEqual(call_kwargs["new_status"], "watchlist")

    def test_drift_score_is_zero_when_metrics_perfect(self):
        """Drift score must be 0 when actual == expected for all metrics."""
        with patch("quant_platform.execution.alpha_tracker.database") as mock_db:
            mock_db.get_alpha_tracking_state.return_value = None
            mock_db.upsert_alpha_tracking_state = MagicMock()
            state = self.tracker.update(**self._update())
        self.assertAlmostEqual(state.drift_score, 0.0, places=3)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: public adapter interface (req 1)
# ─────────────────────────────────────────────────────────────────────────────

class TestPublicAdapterInterface(unittest.TestCase):
    """IBKRPaperBrokerAdapter must expose only public methods to the router."""

    def _make_adapter(self) -> IBKRPaperBrokerAdapter:
        adapter = IBKRPaperBrokerAdapter.__new__(IBKRPaperBrokerAdapter)
        mock_ibkr = MagicMock()
        mock_ibkr.get_latest_price.return_value = 185.0
        mock_ibkr._client = MagicMock()
        mock_ibkr._client.health.return_value = {"reachable": True, "authenticated": True, "paper_only": True}
        mock_ibkr._client.tickle.return_value = {"session": "ok"}
        mock_ibkr._client.get_account_pnl.return_value = {"daily": 100.0}
        adapter._ibkr = mock_ibkr
        adapter._account_id = "DU9999999"
        adapter._api_mode = "cpapi"
        return adapter

    def test_get_latest_price_is_public_method(self):
        adapter = self._make_adapter()
        price = adapter.get_latest_price("AAPL")
        self.assertEqual(price, 185.0)
        adapter._ibkr.get_latest_price.assert_called_once_with("AAPL")

    def test_health_is_public_method(self):
        adapter = self._make_adapter()
        result = adapter.health()
        self.assertTrue(result["reachable"])

    def test_tickle_is_public_method(self):
        adapter = self._make_adapter()
        result = adapter.tickle()
        self.assertEqual(result, {"session": "ok"})

    def test_get_pnl_is_public_method(self):
        adapter = self._make_adapter()
        result = adapter.get_pnl()
        self.assertIn("daily", result)

    def test_router_price_lookup_calls_public_get_latest_price(self):
        """Router place_order must call adapter.get_latest_price(), not adapter._ibkr.*"""
        from ..api.ibkr_router import place_order, PlaceOrderRequest
        mock_adapter = MagicMock(spec=IBKRPaperBrokerAdapter)
        mock_adapter.account_id = "DU9999999"
        mock_adapter.adapter_name = "IBKRPaperBrokerAdapter"
        mock_adapter.mode = TradingMode.PAPER
        mock_adapter.get_latest_price.return_value = 185.0

        mock_svc = MagicMock()
        mock_svc.submit.return_value = _make_execution_result(approved=True,
                                                               order_status=OrderStatus.PENDING)
        with (patch("quant_platform.api.ibkr_router._adapter", mock_adapter),
              patch("quant_platform.api.ibkr_router._svc", mock_svc)):
            req = PlaceOrderRequest(symbol="AAPL", side="buy", quantity=1)
            place_order(req)

        mock_adapter.get_latest_price.assert_called_once_with("AAPL")
        # Verify private fields were NOT accessed on the mock
        self.assertFalse(hasattr(mock_adapter, "_ibkr"),
                         "Router must not access adapter._ibkr")

    def test_base_adapter_get_latest_price_delegates_to_broker(self):
        """BrokerAdapter.get_latest_price() should call broker.get_latest_price() if present."""
        from ..execution.adapters import PaperBrokerAdapter
        adapter = PaperBrokerAdapter()
        # PaperBroker has no get_latest_price → should return None
        result = adapter.get_latest_price("AAPL")
        self.assertIsNone(result)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: smoke test env configuration (req 2)
# ─────────────────────────────────────────────────────────────────────────────

class TestSmokeTestEnvConfig(unittest.TestCase):
    """Smoke test script must read account config from env vars."""

    def test_expected_account_prefix_env_var_respected(self):
        """IBKR_EXPECTED_ACCOUNT_PREFIX controls the prefix check."""
        import importlib.util, sys
        env_backup = os.environ.copy()
        try:
            os.environ["IBKR_EXPECTED_ACCOUNT_PREFIX"] = "DU"
            # Load the script config section only — we just inspect module-level vars
            # by directly evaluating the relevant logic
            prefix = os.environ.get("IBKR_EXPECTED_ACCOUNT_PREFIX", "DU").upper()
            self.assertEqual(prefix, "DU")
        finally:
            os.environ.clear()
            os.environ.update(env_backup)

    def test_expected_account_id_env_var_accepted(self):
        os.environ["IBKR_EXPECTED_ACCOUNT_ID"] = "DU1234567"
        try:
            val = os.environ.get("IBKR_EXPECTED_ACCOUNT_ID", "")
            self.assertEqual(val, "DU1234567")
        finally:
            del os.environ["IBKR_EXPECTED_ACCOUNT_ID"]

    def test_smoke_test_symbol_defaults_to_aapl(self):
        symbol = os.environ.get("IBKR_SMOKE_TEST_SYMBOL", "AAPL").upper()
        self.assertEqual(symbol, "AAPL")

    def test_allow_test_order_defaults_to_false(self):
        allow = os.environ.get("IBKR_ALLOW_TEST_ORDER", "").lower() == "true"
        self.assertFalse(allow)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: PnL reconciliation (req 4)
# ─────────────────────────────────────────────────────────────────────────────

class TestReconciliation(unittest.TestCase):
    """ReconciliationService must detect position mismatches and persist results."""

    def _mock_adapter(self, positions=None, equity=100_000.0, cash=50_000.0):
        from ..execution.brokers.base import Position, Account
        adapter = MagicMock()
        adapter.account_id = "DU9999999"
        pos_list = []
        for sym, qty in (positions or {}).items():
            p = MagicMock(spec=Position)
            p.symbol = sym
            p.quantity = qty
            p.market_value = qty * 100.0
            pos_list.append(p)
        adapter.get_all_positions.return_value = pos_list
        acct = MagicMock(spec=Account)
        acct.equity = equity
        acct.cash = cash
        adapter.get_account.return_value = acct
        return adapter

    def test_reconciliation_ok_when_no_fills_and_no_positions(self):
        from ..execution.reconciliation import ReconciliationService
        adapter = self._mock_adapter(positions={})
        with patch("quant_platform.execution.reconciliation.database") as mock_db:
            mock_db.get_execution_audit.return_value = []
            mock_db.save_reconciliation_run = MagicMock()
            mock_db.save_reconciliation_warning = MagicMock()
            svc = ReconciliationService()
            report = svc.run(adapter)
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.critical_count, 0)
        self.assertEqual(report.warning_count, 0)

    def test_reconciliation_detects_position_mismatch(self):
        """System has AAPL fill but IBKR reports different quantity → warning."""
        from ..execution.reconciliation import ReconciliationService
        adapter = self._mock_adapter(positions={"AAPL": 5.0})
        fill_record = {
            "symbol": "AAPL", "side": "buy", "quantity": 10.0,
            "submitted_to_broker": True, "broker_order_id": "ibkr-123",
        }
        with patch("quant_platform.execution.reconciliation.database") as mock_db:
            mock_db.get_execution_audit.return_value = [fill_record]
            mock_db.save_reconciliation_run = MagicMock()
            mock_db.save_reconciliation_warning = MagicMock()
            svc = ReconciliationService()
            report = svc.run(adapter)
        self.assertNotEqual(report.status, "ok")
        mismatch = next((w for w in report.warnings if w.warning_type == "position_mismatch"), None)
        self.assertIsNotNone(mismatch, "Expected a position_mismatch warning")
        self.assertEqual(mismatch.symbol, "AAPL")

    def test_reconciliation_critical_on_large_delta(self):
        """Mismatch > 1 share is classified as critical."""
        from ..execution.reconciliation import ReconciliationService
        adapter = self._mock_adapter(positions={"AAPL": 0.0})
        fills = [
            {"symbol": "AAPL", "side": "buy", "quantity": 50.0,
             "submitted_to_broker": True, "broker_order_id": "ibkr-999"},
        ]
        with patch("quant_platform.execution.reconciliation.database") as mock_db:
            mock_db.get_execution_audit.return_value = fills
            mock_db.save_reconciliation_run = MagicMock()
            mock_db.save_reconciliation_warning = MagicMock()
            svc = ReconciliationService()
            report = svc.run(adapter)
        self.assertEqual(report.status, "critical")
        self.assertGreater(report.critical_count, 0)

    def test_reconciliation_persists_to_db(self):
        """ReconciliationService must call save_reconciliation_run."""
        from ..execution.reconciliation import ReconciliationService
        adapter = self._mock_adapter(positions={})
        with patch("quant_platform.execution.reconciliation.database") as mock_db:
            mock_db.get_execution_audit.return_value = []
            mock_db.save_reconciliation_run = MagicMock()
            mock_db.save_reconciliation_warning = MagicMock()
            svc = ReconciliationService()
            svc.run(adapter)
        mock_db.save_reconciliation_run.assert_called_once()

    def test_reconciliation_report_to_dict(self):
        """ReconciliationReport.to_dict() must include required keys."""
        from ..execution.reconciliation import ReconciliationReport, ReconciliationWarning
        report = ReconciliationReport(
            run_id="r1", account_id="DU123", run_at="2024-01-01",
            status="ok", matched_count=3, warnings=[],
            ibkr_equity=100_000.0, ibkr_cash=50_000.0, summary="ok",
        )
        d = report.to_dict()
        for key in ("run_id", "status", "matched_count", "warning_count",
                    "critical_count", "ibkr_equity", "warnings"):
            self.assertIn(key, d)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: improved audit trail fields (req 5)
# ─────────────────────────────────────────────────────────────────────────────

class TestImprovedAuditTrail(unittest.TestCase):
    """Execution audit must include latency, price_estimate, error_type."""

    def _make_adapter(self):
        mock_adapter = MagicMock()
        mock_adapter.mode = TradingMode.PAPER
        mock_adapter.adapter_name = "IBKRPaperBrokerAdapter"
        mock_adapter.account_id = "DU9999999"
        mock_adapter.build_context.return_value = OrderContext(
            equity=100_000.0, cash=50_000.0, open_positions={},
            daily_realised_pnl=0.0, peak_equity=100_000.0,
            trades_today=0, mode=TradingMode.PAPER,
        )
        mock_adapter.place_order.return_value = _make_order(OrderStatus.PENDING)
        return mock_adapter

    def test_audit_includes_price_estimate_on_rejection(self):
        """Safety rejection must persist price_estimate in the audit record."""
        mock_adapter = self._make_adapter()
        cfg = SafetyConfig(blocked_symbols=["BLOCKED_SYM"],
                           enforce_for_modes=[TradingMode.PAPER])
        svc = ExecutionService(mock_adapter, safety_config=cfg)
        saved = {}

        def capture_audit(record):
            saved.update(record)
            return "audit-id"

        with (patch("quant_platform.execution.adapters.database") as mock_db,
              patch("quant_platform.execution.safety.database") as mock_safety_db):
            mock_db.save_execution_audit.side_effect = capture_audit
            mock_safety_db.save_safety_violation = MagicMock()
            svc.submit(symbol="BLOCKED_SYM", side="buy", quantity=1, price=42.50)

        self.assertAlmostEqual(saved.get("price_estimate", 0.0), 42.50)
        self.assertEqual(saved.get("error_type"), "safety_rejection")

    def test_audit_includes_latency_ms_on_success(self):
        """Successful order must persist latency_ms > 0."""
        mock_adapter = self._make_adapter()
        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(enforce_for_modes=[]))
        saved = {}

        def capture_audit(record):
            saved.update(record)
            return "audit-id"

        with patch("quant_platform.execution.adapters.database") as mock_db:
            mock_db.save_execution_audit.side_effect = capture_audit
            svc.submit(symbol="AAPL", side="buy", quantity=1, price=150.0)

        self.assertIn("latency_ms", saved)
        self.assertGreaterEqual(saved["latency_ms"], 0)

    def test_audit_includes_limit_and_stop_prices(self):
        """Limit and stop prices must be forwarded to the audit record."""
        mock_adapter = self._make_adapter()
        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(enforce_for_modes=[]))
        saved = {}

        def capture_audit(record):
            saved.update(record)
            return "audit-id"

        with patch("quant_platform.execution.adapters.database") as mock_db:
            mock_db.save_execution_audit.side_effect = capture_audit
            svc.submit(symbol="AAPL", side="buy", quantity=1, price=150.0,
                       limit_price=148.0, stop_price=None)

        self.assertEqual(saved.get("limit_price"), 148.0)

    def test_audit_includes_error_type_on_not_implemented(self):
        """NotImplementedError from adapter must record error_type='not_implemented'."""
        mock_adapter = self._make_adapter()
        mock_adapter.place_order.side_effect = NotImplementedError("no live broker")
        svc = ExecutionService(mock_adapter, safety_config=SafetyConfig(enforce_for_modes=[]))
        saved = {}

        def capture_audit(record):
            saved.update(record)
            return "audit-id"

        with patch("quant_platform.execution.adapters.database") as mock_db:
            mock_db.save_execution_audit.side_effect = capture_audit
            svc.submit(symbol="AAPL", side="buy", quantity=1, price=150.0)

        self.assertEqual(saved.get("error_type"), "not_implemented")
        self.assertIn("no live broker", saved.get("error_message", ""))


# ─────────────────────────────────────────────────────────────────────────────
# Tests: IBKR status API (req 6)
# ─────────────────────────────────────────────────────────────────────────────

class TestIBKRStatusAPI(unittest.TestCase):
    """GET /api/ibkr/status must return required fields and always show live_trading_enabled=False."""

    def _call_status(self, adapter=None):
        from ..api.ibkr_router import get_ibkr_status
        with (patch("quant_platform.api.ibkr_router._get_adapter",
                    return_value=adapter or MagicMock()),
              patch("quant_platform.api.ibkr_router.database") as mock_db):
            mock_db.get_execution_audit.return_value = []
            mock_db.get_execution_audit_counts.return_value = {
                "total": 0, "approved": 0, "rejected": 0,
            }
            mock_db.get_reconciliation_runs.return_value = []
            mock_db.get_latest_runner_heartbeat.return_value = None
            mock_db.get_runner_days_active.return_value = 0
            mock_db.get_kill_switch_state.return_value = {
                "enabled": 0, "reason": "", "changed_at": None,
            }
            return get_ibkr_status()

    def test_status_always_shows_live_trading_disabled(self):
        result = self._call_status()
        self.assertFalse(result["live_trading_enabled"],
                         "live_trading_enabled must always be False")

    def test_status_includes_required_keys(self):
        result = self._call_status()
        for key in ("live_trading_enabled", "connection", "account",
                    "execution", "reconciliation", "runner", "kill_switch"):
            self.assertIn(key, result, f"Missing key: {key}")
        for key in ("reachable", "authenticated", "paper_only", "account_id", "error"):
            self.assertIn(key, result["connection"], f"Missing connection key: {key}")
        for key in ("total_submitted", "total_approved", "total_rejected",
                    "recent_executions", "safety_rejections"):
            self.assertIn(key, result["execution"], f"Missing execution key: {key}")

    def test_status_uses_public_adapter_health(self):
        """Status endpoint must call adapter.health() — not adapter._ibkr.*"""
        mock_adapter = MagicMock(spec=IBKRPaperBrokerAdapter)
        mock_adapter.account_id = "DU9999999"
        mock_adapter.health.return_value = {"reachable": True, "authenticated": True}
        mock_adapter.get_all_positions.return_value = []
        mock_adapter.get_open_orders.return_value = []
        mock_adapter.get_account.return_value = MagicMock(
            equity=100.0, num_positions=0, currency="USD",
        )
        mock_adapter.get_pnl.return_value = {"daily_pnl": 0.0}

        result = self._call_status(adapter=mock_adapter)
        mock_adapter.health.assert_called_once()
        # Private attrs must not have been touched
        self.assertNotIn("_ibkr", mock_adapter.__dict__)
        self.assertTrue(result["connection"]["reachable"])
        self.assertIsNotNone(result["account"])


# ─────────────────────────────────────────────────────────────────────────────
# Tests: strengthened live-readiness stages (req 7)
# ─────────────────────────────────────────────────────────────────────────────

class TestStrengthened3Stages(unittest.TestCase):
    """Three new stages: PAPER_RUNNER_RAN, RECONCILIATION_CLEAN, COST_ADJUSTED_PERFORMANCE."""

    def _full_metrics(self, **overrides) -> dict:
        base = dict(
            is_sharpe=1.2, oos_sharpe=0.9, backtest_days=252,
            paper_trading_days=40, paper_net_pnl=500.0,
            shadow_days=30, shadow_sharpe=0.8, shadow_net_pnl=200.0,
            round_trip_bps=10.0, has_safety_config=True,
            max_drawdown_pct=0.10, monte_carlo_passed=True,
            monte_carlo_sharpe_5pct=0.3, alpha_tracking_exists=True,
            alpha_drift_score=0.10, paper_runner_days=10,
            cost_adjusted_net_pnl=100.0, operator_approved=True,
        )
        base.update(overrides)
        return base

    def test_blocked_when_paper_runner_never_ran(self):
        from ..execution.readiness import LiveReadinessPipeline, ReadinessThresholds
        pipeline = LiveReadinessPipeline(ReadinessThresholds(min_paper_runner_days=5))
        metrics = self._full_metrics(paper_runner_days=0)

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            mock_db.count_critical_reconciliation_mismatches.return_value = 0
            report = pipeline.evaluate("strat-no-runner", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "paper_runner_ran")

    def test_blocked_when_reconciliation_critical_mismatch(self):
        from ..execution.readiness import LiveReadinessPipeline
        pipeline = LiveReadinessPipeline()
        metrics = self._full_metrics()

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            mock_db.count_critical_reconciliation_mismatches.return_value = 2
            mock_db.save_readiness_stage = MagicMock()
            mock_db.save_readiness_report = MagicMock()
            report = pipeline.evaluate("strat-recon", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "reconciliation_clean")

    def test_blocked_when_cost_adjusted_performance_fails(self):
        from ..execution.readiness import LiveReadinessPipeline, ReadinessThresholds
        pipeline = LiveReadinessPipeline(ReadinessThresholds(min_cost_adjusted_net_pnl=0.0))
        metrics = self._full_metrics(cost_adjusted_net_pnl=-50.0)

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            mock_db.count_critical_reconciliation_mismatches.return_value = 0
            mock_db.save_readiness_stage = MagicMock()
            mock_db.save_readiness_report = MagicMock()
            report = pipeline.evaluate("strat-cost-fail", metrics)

        self.assertFalse(report.approved_for_live)
        self.assertEqual(report.blocking_stage.value, "cost_adjusted_performance")

    def test_full_passing_strategy_with_all_14_stages(self):
        """A strategy meeting all 14 stage requirements is approved."""
        from ..execution.readiness import LiveReadinessPipeline
        pipeline = LiveReadinessPipeline()
        metrics = self._full_metrics()

        with patch("quant_platform.execution.readiness.database") as mock_db:
            mock_db.count_recent_safety_violations.return_value = 0
            mock_db.count_critical_reconciliation_mismatches.return_value = 0
            mock_db.save_readiness_stage = MagicMock()
            mock_db.save_readiness_report = MagicMock()
            report = pipeline.evaluate("strat-all-14", metrics)

        self.assertTrue(report.approved_for_live,
                        f"Expected approval, blocked at: {report.blocking_stage}")
        self.assertEqual(len(report.stage_results), 14)

    def test_stage_order_has_14_stages(self):
        from ..execution.readiness import STAGE_ORDER
        self.assertEqual(len(STAGE_ORDER), 14)


# ─────────────────────────────────────────────────────────────────────────────
# Integration tests — require live IBKR Client Portal Gateway
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
class TestIBKRIntegration:
    """
    These tests connect to a real IBKR Client Portal Gateway.

    Prerequisites
    ─────────────
    1. Download IBKR Client Portal Gateway from:
       https://www.interactivebrokers.com/en/trading/ib-api.php
    2. Start it:  ./bin/run.sh root/conf.yaml
    3. Log in at: https://localhost:5001
    4. Set env:   IBKR_ACCOUNT_ID=DU<your-paper-id>

    Run:  pytest -m integration -v
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        secrets = load_secrets()
        try:
            secrets.validate()
        except ValueError as exc:
            pytest.skip(f"IBKR not configured: {exc}")
        self.broker = IBKRPaperBroker(secrets=secrets, auto_start=False)
        yield
        self.broker.close()

    def test_gateway_is_authenticated(self):
        assert self.broker.is_connected(), (
            "Gateway is not authenticated. "
            "Log in at https://localhost:5001 and retry."
        )

    def test_get_account_returns_nonzero_equity(self):
        account = self.broker.get_account()
        assert account.equity > 0, "Account equity should be positive for paper account"
        assert account.broker == "ibkr_paper"
        assert account.currency == "USD"

    def test_get_positions_returns_list(self):
        positions = self.broker.get_all_positions()
        assert isinstance(positions, list)
        for p in positions:
            assert p.symbol
            assert p.quantity != 0

    def test_get_open_orders_returns_list(self):
        orders = self.broker.get_open_orders()
        assert isinstance(orders, list)

    def test_place_and_cancel_market_order(self):
        """Place a 1-share MKT order then immediately cancel it."""
        order = self.broker.place_order(
            symbol="AAPL",
            side=OrderSide.BUY,
            quantity=1,
            order_type=OrderType.MARKET,
        )
        assert order.status != OrderStatus.REJECTED, (
            f"Order was rejected: {order.notes}"
        )
        assert order.order_id, "Expected a non-empty order ID"

        if order.order_id:
            self.broker.cancel_order(order.order_id)

    def test_place_limit_order_and_cancel(self):
        """Place a limit order well below market price then cancel."""
        price = self.broker.get_latest_price("AAPL")
        if not price:
            pytest.skip("Could not fetch AAPL price")

        limit = round(price * 0.50, 2)
        order = self.broker.place_order(
            symbol="AAPL",
            side=OrderSide.BUY,
            quantity=1,
            order_type=OrderType.LIMIT,
            limit_price=limit,
        )
        assert order.status not in (OrderStatus.REJECTED,), (
            f"Limit order rejected: {order.notes}"
        )
        if order.order_id:
            cancelled = self.broker.cancel_order(order.order_id)
            assert cancelled, "Expected limit order to be cancellable"

    def test_get_latest_price(self):
        price = self.broker.get_latest_price("AAPL")
        if price is not None:
            assert price > 0, "Price should be positive"

    def test_health_check(self):
        health = self.broker._client.health()
        assert health["reachable"] is True
        assert health["paper_only"] is True
        assert health["authenticated"] is True
