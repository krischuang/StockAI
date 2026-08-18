"""
Tests for the IBKR paper order test flow.

Test structure
──────────────
  TestContractSearchParsing   — secdef/search response handling
  TestPaperTestOrderPayload   — order body construction and validation
  TestConfirmationDetection   — detecting confirmation prompts vs order results
  TestConfirmationReplyFlow   — multi-round reply confirmation
  TestPaperTestOrderRouter    — router safety, account check, route wiring
  TestRawOrderMethods         — IBKRClient.place_order_raw / confirm_order_reply
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, call, patch

import pytest

from ..execution.adapters import IBKRPaperBrokerAdapter
from ..execution.brokers.ibkr.client import IBKRAuthError, IBKRClient, IBKRClientError
from ..execution.brokers.ibkr.paper_broker import IBKRPaperBroker
from ..execution.brokers.ibkr.secrets import IBKRSecrets


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _paper_secrets(**kwargs) -> IBKRSecrets:
    defaults = {"gateway_url": "https://localhost:5001", "account_id": "DU9999999"}
    defaults.update(kwargs)
    return IBKRSecrets(**defaults)


def _make_mock_client() -> MagicMock:
    client = MagicMock(spec=IBKRClient)
    client._secrets = _paper_secrets()
    return client


def _make_adapter(account_id: str = "DU9999999") -> IBKRPaperBrokerAdapter:
    adapter = IBKRPaperBrokerAdapter.__new__(IBKRPaperBrokerAdapter)
    broker = MagicMock(spec=IBKRPaperBroker)
    broker._account_id = account_id
    broker._client = _make_mock_client()
    adapter._ibkr = broker
    adapter._account_id = account_id
    adapter._api_mode = "cpapi"
    return adapter


# ─────────────────────────────────────────────────────────────────────────────
# Tests: contract search parsing
# ─────────────────────────────────────────────────────────────────────────────

class TestContractSearchParsing(unittest.TestCase):

    def _client(self) -> IBKRClient:
        import httpx
        client = IBKRClient(_paper_secrets())
        client._session = MagicMock()
        return client

    def _mock_resp(self, data, status=200):
        import httpx, json
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = status
        resp.json.return_value = data
        resp.content = json.dumps(data).encode()
        return resp

    def test_search_returns_list_on_success(self):
        client = self._client()
        ibkr_response = [
            {
                "conid": 265598,
                "companyName": "APPLE INC",
                "symbol": "AAPL",
                "description": "AAPL",
                "sections": [{"secType": "STK"}],
            }
        ]
        client._session.get.return_value = self._mock_resp(ibkr_response)
        results = client.search_contracts("AAPL")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["conid"], 265598)
        self.assertEqual(results[0]["companyName"], "APPLE INC")

    def test_search_returns_empty_list_on_non_list_response(self):
        client = self._client()
        client._session.get.return_value = self._mock_resp({"error": "not found"})
        results = client.search_contracts("AAPL")
        self.assertEqual(results, [])

    def test_search_returns_multiple_contracts(self):
        client = self._client()
        ibkr_response = [
            {"conid": 265598, "symbol": "AAPL", "companyName": "APPLE INC", "sections": [{"secType": "STK"}]},
            {"conid": 8894,   "symbol": "AAPL", "companyName": "AAPL OPT", "sections": [{"secType": "OPT"}]},
        ]
        client._session.get.return_value = self._mock_resp(ibkr_response)
        results = client.search_contracts("AAPL")
        self.assertEqual(len(results), 2)

    def test_search_passes_name_param(self):
        client = self._client()
        client._session.get.return_value = self._mock_resp([])
        client.search_contracts("AAPL", name=True)
        call_args = client._session.get.call_args
        # search_contracts always passes params as a kwarg (see IBKRClient._get)
        params = call_args.kwargs.get("params") or {}
        self.assertIn("name", params)
        self.assertEqual(params["name"], "true")

    def test_search_raises_on_auth_error(self):
        client = self._client()
        import httpx
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 401
        resp.content = b"not authenticated"
        client._session.get.return_value = resp
        with self.assertRaises(IBKRAuthError):
            client.search_contracts("AAPL")

    def test_adapter_search_delegates_to_client(self):
        adapter = _make_adapter()
        expected = [{"conid": 265598, "symbol": "AAPL"}]
        adapter._ibkr._client.search_contracts.return_value = expected
        results = adapter.search_contracts("AAPL")
        self.assertEqual(results, expected)
        adapter._ibkr._client.search_contracts.assert_called_once_with("AAPL", name=False)

    def test_contract_search_route_returns_symbol_and_contracts(self):
        from ..api.ibkr_router import search_contracts
        mock_adapter = _make_adapter()
        mock_adapter._ibkr._client.search_contracts.return_value = [
            {"conid": 265598, "symbol": "AAPL", "companyName": "APPLE INC"}
        ]
        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=mock_adapter):
            result = search_contracts(symbol="AAPL")
        self.assertEqual(result["symbol"], "AAPL")
        self.assertEqual(len(result["contracts"]), 1)
        self.assertEqual(result["contracts"][0]["conid"], 265598)

    def test_contract_search_route_normalises_symbol_to_upper(self):
        from ..api.ibkr_router import search_contracts
        mock_adapter = _make_adapter()
        mock_adapter._ibkr._client.search_contracts.return_value = []
        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=mock_adapter):
            result = search_contracts(symbol="aapl")
        self.assertEqual(result["symbol"], "AAPL")

    def test_contract_search_route_raises_400_on_empty_symbol(self):
        from ..api.ibkr_router import search_contracts
        from fastapi import HTTPException
        with patch("quant_platform.api.ibkr_router._get_adapter"):
            with self.assertRaises(HTTPException) as ctx:
                search_contracts(symbol="   ")
        self.assertEqual(ctx.exception.status_code, 400)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: order payload construction
# ─────────────────────────────────────────────────────────────────────────────

class TestPaperTestOrderPayload(unittest.TestCase):

    def _call_route(self, mock_adapter, **req_kwargs):
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        req = PaperTestOrderRequest(**req_kwargs)
        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=mock_adapter):
            return place_paper_test_order(req)

    def test_market_order_payload_structure(self):
        """MKT order body has required fields and no price."""
        adapter = _make_adapter()
        adapter._ibkr._client.place_order_raw.return_value = [{"orderId": 1}]
        captured = {}

        def capture(account_id, orders):
            captured["account_id"] = account_id
            captured["orders"] = orders
            return [{"orderId": 1, "orderStatus": "PreSubmitted"}]

        adapter._ibkr._client.place_order_raw.side_effect = capture

        self._call_route(adapter, conid=265598, side="BUY", orderType="MKT", quantity=1)

        orders = captured["orders"]
        self.assertEqual(len(orders), 1)
        body = orders[0]
        self.assertEqual(body["conid"], 265598)
        self.assertEqual(body["side"], "BUY")
        self.assertEqual(body["orderType"], "MKT")
        self.assertEqual(body["quantity"], 1)
        self.assertIn("acctId", body)
        self.assertEqual(body["acctId"], "DU9999999")
        self.assertNotIn("price", body)

    def test_limit_order_payload_includes_price(self):
        """LMT order body must include price field."""
        adapter = _make_adapter()
        captured = {}

        def capture(account_id, orders):
            captured["orders"] = orders
            return [{"orderId": 2, "orderStatus": "PreSubmitted"}]

        adapter._ibkr._client.place_order_raw.side_effect = capture

        self._call_route(adapter, conid=265598, side="BUY", orderType="LMT",
                         quantity=5, price=150.00)

        body = captured["orders"][0]
        self.assertEqual(body["orderType"], "LMT")
        self.assertAlmostEqual(body["price"], 150.00)

    def test_limit_order_without_price_raises_422(self):
        """LMT without price must be rejected at validation."""
        from fastapi import HTTPException
        adapter = _make_adapter()
        with self.assertRaises(HTTPException) as ctx:
            self._call_route(adapter, conid=265598, side="BUY", orderType="LMT", quantity=1)
        self.assertEqual(ctx.exception.status_code, 422)

    def test_outside_rth_default_is_false(self):
        adapter = _make_adapter()
        captured = {}

        def capture(account_id, orders):
            captured["orders"] = orders
            return [{"orderId": 3}]

        adapter._ibkr._client.place_order_raw.side_effect = capture
        self._call_route(adapter, conid=265598, side="SELL", orderType="MKT", quantity=1)
        self.assertFalse(captured["orders"][0]["outsideRTH"])

    def test_outside_rth_forwarded_when_true(self):
        adapter = _make_adapter()
        captured = {}

        def capture(account_id, orders):
            captured["orders"] = orders
            return [{"orderId": 4}]

        adapter._ibkr._client.place_order_raw.side_effect = capture
        self._call_route(adapter, conid=265598, side="BUY", orderType="MKT",
                         quantity=1, outsideRTH=True)
        self.assertTrue(captured["orders"][0]["outsideRTH"])

    def test_sec_type_is_stk(self):
        adapter = _make_adapter()
        captured = {}

        def capture(account_id, orders):
            captured["orders"] = orders
            return [{"orderId": 5}]

        adapter._ibkr._client.place_order_raw.side_effect = capture
        self._call_route(adapter, conid=265598, side="BUY", orderType="MKT", quantity=1)
        self.assertEqual(captured["orders"][0]["secType"], "STK")

    def test_default_quantity_is_one(self):
        """Pydantic model default quantity should be 1.0."""
        from ..api.ibkr_router import PaperTestOrderRequest
        req = PaperTestOrderRequest(conid=265598, side="BUY")
        self.assertAlmostEqual(req.quantity, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: confirmation response detection
# ─────────────────────────────────────────────────────────────────────────────

class TestConfirmationDetection(unittest.TestCase):
    """
    IBKR CP returns a list after order placement.  The first element is either:
      - Confirmation prompt: {"id": "abc", "message": ["Warning..."]}
      - Order result:        {"orderId": 123, "orderStatus": "PreSubmitted"}
    """

    def _is_confirmation(self, response) -> bool:
        """Mirrors the detection logic used by the frontend and in tests."""
        items = response if isinstance(response, list) else [response]
        for item in items:
            if isinstance(item, dict) and "id" in item and "message" in item:
                if "orderId" not in item and "order_id" not in item:
                    return True
        return False

    def _is_order_result(self, response) -> bool:
        items = response if isinstance(response, list) else [response]
        for item in items:
            if isinstance(item, dict) and ("orderId" in item or "order_id" in item):
                return True
        return False

    def test_list_with_id_and_message_is_confirmation(self):
        response = [{"id": "reply-abc123", "message": ["Warning: Outside regular trading hours"]}]
        self.assertTrue(self._is_confirmation(response))
        self.assertFalse(self._is_order_result(response))

    def test_list_with_order_id_is_order_result(self):
        response = [{"orderId": 987654, "orderStatus": "PreSubmitted", "order_id": "987654"}]
        self.assertFalse(self._is_confirmation(response))
        self.assertTrue(self._is_order_result(response))

    def test_item_with_both_id_and_order_id_is_order_result(self):
        """If orderId is present alongside id, it's an order result (already confirmed)."""
        response = [{"id": "some-id", "orderId": 100, "orderStatus": "Submitted"}]
        self.assertFalse(self._is_confirmation(response))
        self.assertTrue(self._is_order_result(response))

    def test_empty_response_is_neither(self):
        self.assertFalse(self._is_confirmation([]))
        self.assertFalse(self._is_order_result([]))

    def test_dict_response_with_id_is_confirmation(self):
        """Single dict (not wrapped in list) with id+message is a confirmation."""
        response = {"id": "reply-xyz", "message": ["Please confirm this order"]}
        self.assertTrue(self._is_confirmation(response))

    def test_multiple_warnings_first_one_returned(self):
        """When IBKR returns multiple warnings, the first id should be used."""
        response = [
            {"id": "warn-001", "message": ["First warning"]},
            {"id": "warn-002", "message": ["Second warning"]},
        ]
        self.assertTrue(self._is_confirmation(response))
        items = response if isinstance(response, list) else [response]
        first_warning = next(
            (item for item in items if "id" in item and "message" in item),
            None,
        )
        self.assertIsNotNone(first_warning)
        self.assertEqual(first_warning["id"], "warn-001")

    def test_route_passes_ibkr_response_through_unchanged(self):
        """place_paper_test_order returns whatever IBKR sends, no transformation."""
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        ibkr_warning = [{"id": "reply-abc", "message": ["Warning: order outside RTH"]}]
        adapter = _make_adapter()
        adapter._ibkr._client.place_order_raw.return_value = ibkr_warning

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            result = place_paper_test_order(PaperTestOrderRequest(
                conid=265598, side="BUY", orderType="MKT", quantity=1,
            ))

        self.assertEqual(result["response"], ibkr_warning)
        self.assertEqual(result["account_id"], "DU9999999")


# ─────────────────────────────────────────────────────────────────────────────
# Tests: multi-round reply confirmation flow
# ─────────────────────────────────────────────────────────────────────────────

class TestConfirmationReplyFlow(unittest.TestCase):

    def test_reply_route_returns_ibkr_response_unchanged(self):
        from ..api.ibkr_router import confirm_reply
        final_order = [{"orderId": 55, "orderStatus": "PreSubmitted"}]
        adapter = _make_adapter()
        adapter._ibkr._client.confirm_order_reply.return_value = final_order

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            result = confirm_reply(reply_id="reply-abc123")

        self.assertEqual(result["reply_id"], "reply-abc123")
        self.assertEqual(result["response"], final_order)

    def test_reply_route_passes_correct_id_to_client(self):
        from ..api.ibkr_router import confirm_reply
        adapter = _make_adapter()
        adapter._ibkr._client.confirm_order_reply.return_value = [{"orderId": 1}]

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            confirm_reply(reply_id="specific-reply-id-xyz")

        adapter._ibkr._client.confirm_order_reply.assert_called_once_with("specific-reply-id-xyz")

    def test_two_round_confirmation_flow(self):
        """After first confirm, IBKR sends another warning, then the final order."""
        from ..api.ibkr_router import confirm_reply
        adapter = _make_adapter()

        call_count = [0]

        def reply_side_effect(reply_id):
            call_count[0] += 1
            if call_count[0] == 1:
                return [{"id": "second-warning", "message": ["Another warning"]}]
            return [{"orderId": 999, "orderStatus": "PreSubmitted"}]

        adapter._ibkr._client.confirm_order_reply.side_effect = reply_side_effect

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            # Round 1: returns second warning
            r1 = confirm_reply(reply_id="first-warning")
            self.assertIsNotNone(r1["response"])
            r1_items = r1["response"] if isinstance(r1["response"], list) else [r1["response"]]
            self.assertIn("id", r1_items[0])

            # Round 2: returns final order
            second_reply_id = r1_items[0]["id"]
            r2 = confirm_reply(reply_id=second_reply_id)
            r2_items = r2["response"] if isinstance(r2["response"], list) else [r2["response"]]
            self.assertIn("orderId", r2_items[0])
            self.assertEqual(r2_items[0]["orderId"], 999)

    def test_adapter_confirm_delegates_to_client(self):
        adapter = _make_adapter()
        expected = [{"orderId": 42, "orderStatus": "Submitted"}]
        adapter._ibkr._client.confirm_order_reply.return_value = expected

        result = adapter.confirm_order_reply("my-reply-id")
        self.assertEqual(result, expected)
        adapter._ibkr._client.confirm_order_reply.assert_called_once_with("my-reply-id")

    def test_reply_route_raises_401_on_auth_error(self):
        from ..api.ibkr_router import confirm_reply
        from fastapi import HTTPException
        adapter = _make_adapter()
        adapter._ibkr._client.confirm_order_reply.side_effect = IBKRAuthError("not auth")

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            with self.assertRaises(HTTPException) as ctx:
                confirm_reply(reply_id="any-id")
        self.assertEqual(ctx.exception.status_code, 401)

    def test_reply_route_raises_502_on_client_error(self):
        from ..api.ibkr_router import confirm_reply
        from fastapi import HTTPException
        adapter = _make_adapter()
        adapter._ibkr._client.confirm_order_reply.side_effect = IBKRClientError("gateway error")

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            with self.assertRaises(HTTPException) as ctx:
                confirm_reply(reply_id="any-id")
        self.assertEqual(ctx.exception.status_code, 502)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: router safety — live account blocked
# ─────────────────────────────────────────────────────────────────────────────

class TestPaperTestOrderRouter(unittest.TestCase):

    def _adapter(self, account_id: str = "DU9999999") -> IBKRPaperBrokerAdapter:
        return _make_adapter(account_id)

    def test_live_account_blocked_with_403(self):
        """Non-DU (live) account must be rejected with HTTP 403."""
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        from fastapi import HTTPException
        adapter = self._adapter(account_id="U1234567")  # live account
        adapter._ibkr._client.place_order_raw.return_value = [{"orderId": 1}]

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            with self.assertRaises(HTTPException) as ctx:
                place_paper_test_order(PaperTestOrderRequest(
                    conid=265598, side="BUY", orderType="MKT", quantity=1,
                ))
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertIn("DU", ctx.exception.detail)

    def test_live_account_never_reaches_ibkr_api(self):
        """place_order_raw must NOT be called when account is blocked."""
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        from fastapi import HTTPException
        adapter = self._adapter(account_id="U1234567")

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            try:
                place_paper_test_order(PaperTestOrderRequest(
                    conid=265598, side="BUY", orderType="MKT", quantity=1,
                ))
            except Exception:
                pass

        adapter._ibkr._client.place_order_raw.assert_not_called()

    def test_du_paper_account_proceeds_to_ibkr(self):
        """A valid DU* account should allow the order to reach IBKR."""
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        adapter = self._adapter(account_id="DU9999999")
        adapter._ibkr._client.place_order_raw.return_value = [
            {"orderId": 77, "orderStatus": "PreSubmitted"}
        ]

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            result = place_paper_test_order(PaperTestOrderRequest(
                conid=265598, side="BUY", orderType="MKT", quantity=1,
            ))

        adapter._ibkr._client.place_order_raw.assert_called_once()
        self.assertEqual(result["account_id"], "DU9999999")

    def test_paper_test_route_raises_401_on_auth_error(self):
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        from fastapi import HTTPException
        adapter = self._adapter()
        adapter._ibkr._client.place_order_raw.side_effect = IBKRAuthError("session expired")

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            with self.assertRaises(HTTPException) as ctx:
                place_paper_test_order(PaperTestOrderRequest(
                    conid=265598, side="BUY", orderType="MKT", quantity=1,
                ))
        self.assertEqual(ctx.exception.status_code, 401)

    def test_paper_test_route_raises_502_on_gateway_error(self):
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        from fastapi import HTTPException
        adapter = self._adapter()
        adapter._ibkr._client.place_order_raw.side_effect = IBKRClientError("insufficient margin")

        with patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter):
            with self.assertRaises(HTTPException) as ctx:
                place_paper_test_order(PaperTestOrderRequest(
                    conid=265598, side="BUY", orderType="MKT", quantity=1,
                ))
        self.assertEqual(ctx.exception.status_code, 502)

    def test_new_routes_are_registered_on_router(self):
        """contract/search, orders/paper-test, orders/reply/{id} must be on the router.
        The /api/ibkr prefix is baked into APIRouter(prefix=...) itself (see
        ibkr_router.router), so routes on the router object already include it —
        app.include_router() in main.py adds no further prefix."""
        import quant_platform.api.ibkr_router as router_module
        routes = {r.path for r in router_module.router.routes}
        self.assertIn("/api/ibkr/contract/search", routes)
        self.assertIn("/api/ibkr/orders/paper-test", routes)
        self.assertIn("/api/ibkr/orders/reply/{reply_id}", routes)

    def test_paper_test_does_not_use_execution_service(self):
        """paper-test must NOT route through ExecutionService (SafetyGuardrails bypass)."""
        import quant_platform.api.ibkr_router as router_module
        # Verify _get_service is not called by place_paper_test_order
        from ..api.ibkr_router import place_paper_test_order, PaperTestOrderRequest
        adapter = self._adapter()
        adapter._ibkr._client.place_order_raw.return_value = [{"orderId": 1}]

        mock_svc = MagicMock()
        with (patch("quant_platform.api.ibkr_router._get_adapter", return_value=adapter),
              patch("quant_platform.api.ibkr_router._get_service", return_value=mock_svc)):
            place_paper_test_order(PaperTestOrderRequest(
                conid=265598, side="BUY", orderType="MKT", quantity=1,
            ))

        mock_svc.submit.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: IBKRClient raw order methods
# ─────────────────────────────────────────────────────────────────────────────

class TestRawOrderMethods(unittest.TestCase):

    def _client(self) -> IBKRClient:
        client = IBKRClient(_paper_secrets())
        client._session = MagicMock()
        return client

    def _mock_resp(self, data, status=200):
        import httpx, json
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = status
        resp.json.return_value = data
        resp.content = json.dumps(data).encode()
        return resp

    def test_place_order_raw_posts_to_correct_endpoint(self):
        client = self._client()
        response_data = [{"id": "reply-abc", "message": ["warning"]}]
        client._session.post.return_value = self._mock_resp(response_data)

        result = client.place_order_raw("DU9999999", [{"conid": 265598, "side": "BUY"}])
        self.assertEqual(result, response_data)

        call_url = client._session.post.call_args[0][0]
        self.assertIn("/iserver/account/DU9999999/orders", call_url)

    def test_place_order_raw_does_not_auto_confirm(self):
        """place_order_raw must NOT call _resolve_order_reply."""
        client = self._client()
        warning_response = [{"id": "warn-001", "message": ["Please confirm"]}]
        client._session.post.return_value = self._mock_resp(warning_response)

        result = client.place_order_raw("DU9999999", [{"conid": 265598}])
        # Should return the raw warning, not recurse into reply
        self.assertEqual(result, warning_response)
        # Only one POST call (to /orders), not a second one to /reply/...
        self.assertEqual(client._session.post.call_count, 1)

    def test_confirm_order_reply_posts_to_reply_endpoint(self):
        client = self._client()
        order_result = [{"orderId": 888, "orderStatus": "PreSubmitted"}]
        client._session.post.return_value = self._mock_resp(order_result)

        result = client.confirm_order_reply("my-reply-id-xyz")
        self.assertEqual(result, order_result)

        call_url = client._session.post.call_args[0][0]
        self.assertIn("/iserver/reply/my-reply-id-xyz", call_url)

    def test_confirm_order_reply_sends_confirmed_true(self):
        client = self._client()
        client._session.post.return_value = self._mock_resp([{"orderId": 1}])
        client.confirm_order_reply("abc123")

        call_body = client._session.post.call_args[1].get("json") or client._session.post.call_args[0][1]
        self.assertTrue(call_body.get("confirmed"))

    def test_place_order_raw_raises_client_error_on_400(self):
        client = self._client()
        import httpx, json
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 400
        resp.json.return_value = {"error": "invalid conid"}
        resp.content = b'{"error": "invalid conid"}'
        client._session.post.return_value = resp
        with self.assertRaises(IBKRClientError):
            client.place_order_raw("DU9999999", [{"conid": 0}])

    def test_adapter_place_order_raw_injects_acct_id(self):
        """Adapter.place_order_raw() must inject acctId before forwarding to client."""
        adapter = _make_adapter(account_id="DU8888888")
        adapter._ibkr._client.place_order_raw.return_value = [{"orderId": 1}]

        orders_sent_to_client = []

        def capture(account_id, orders):
            orders_sent_to_client.extend(orders)
            return [{"orderId": 1}]

        adapter._ibkr._client.place_order_raw.side_effect = capture

        adapter.place_order_raw([{"conid": 265598, "side": "BUY", "orderType": "MKT"}])

        self.assertEqual(len(orders_sent_to_client), 1)
        self.assertEqual(orders_sent_to_client[0]["acctId"], "DU8888888")
        self.assertEqual(orders_sent_to_client[0]["conid"], 265598)

    def test_adapter_place_order_raw_preserves_order_fields(self):
        """acctId injection must not drop any other fields from the order dict."""
        adapter = _make_adapter(account_id="DU9999999")
        original_order = {
            "conid": 265598, "secType": "STK", "side": "SELL",
            "orderType": "LMT", "quantity": 5, "price": 175.00,
            "tif": "DAY", "outsideRTH": False,
        }
        captured = []

        def capture(account_id, orders):
            captured.extend(orders)
            return [{"orderId": 1}]

        adapter._ibkr._client.place_order_raw.side_effect = capture
        adapter.place_order_raw([original_order])

        injected = captured[0]
        for key, val in original_order.items():
            self.assertEqual(injected[key], val, f"Field '{key}' was lost or changed")
