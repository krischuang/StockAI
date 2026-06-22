"""
Low-level HTTP client for the IBKR Client Portal Gateway.

The Client Portal Gateway (CPG) is a Java application that runs locally
and proxies requests to IBKR's servers.  It uses a self-signed TLS
certificate and a session-cookie scheme — every 55 seconds the client
must POST /tickle or the session is silently dropped.

Usage
─────
    client = IBKRClient(secrets)
    client.start_tickle()               # start background keepalive
    status = client.auth_status()       # check authentication
    accounts = client.get_accounts()    # list accounts
    ...
    client.stop_tickle()                # cleanup
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from typing import Any

import httpx

from .secrets import IBKRSecrets, load_secrets

logger = logging.getLogger(__name__)

# IBKR price field IDs (market-data snapshot)
_FIELD_LAST_PRICE  = "31"
_FIELD_BID         = "84"
_FIELD_ASK         = "86"

# IBKR order type mapping
ORDER_TYPE_MAP = {
    "market":     "MKT",
    "limit":      "LMT",
    "stop":       "STP",
    "stop_limit": "STPLMT",
}

# IBKR TIF mapping
TIF_DAY = "DAY"
TIF_GTC = "GTC"


class IBKRClientError(Exception):
    """Raised when the IBKR Client Portal API returns an error."""


class IBKRAuthError(IBKRClientError):
    """Raised when the gateway is not authenticated."""


class IBKRClient:
    """
    Thin HTTP wrapper around the IBKR Client Portal Gateway REST API.

    Thread-safe: a background thread tickles the session. All request
    methods are synchronous and safe to call from any thread.
    """

    def __init__(self, secrets: IBKRSecrets | None = None) -> None:
        self._secrets = secrets or load_secrets()
        self._base = self._secrets.gateway_url.rstrip("/") + "/v1/api"
        self._session = httpx.Client(
            verify=self._secrets.ssl_verify,
            timeout=30.0,
            follow_redirects=True,
        )
        if not self._secrets.ssl_verify:
            # Suppress InsecureRequestWarning when available (installed via requests)
            try:
                import urllib3
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            except ImportError:
                pass

        self._tickle_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._conid_cache: dict[str, int] = {}   # symbol → conid
        self._lock = threading.Lock()

    # ── Session management ────────────────────────────────────────────────────

    def start_tickle(self) -> None:
        """Start the background keepalive thread."""
        if self._tickle_thread and self._tickle_thread.is_alive():
            return
        self._stop_event.clear()
        interval = self._secrets.tickle_interval_seconds
        self._tickle_thread = threading.Thread(
            target=self._tickle_loop,
            args=(interval,),
            daemon=True,
            name="ibkr-tickle",
        )
        self._tickle_thread.start()
        logger.info("IBKR tickle thread started (interval=%ds)", interval)

    def stop_tickle(self) -> None:
        """Stop the background keepalive thread."""
        self._stop_event.set()
        if self._tickle_thread:
            self._tickle_thread.join(timeout=5)
        logger.info("IBKR tickle thread stopped")

    def _tickle_loop(self, interval: int) -> None:
        while not self._stop_event.wait(interval):
            try:
                self.tickle()
            except Exception as exc:
                logger.warning("IBKR tickle failed: %s", exc)

    def tickle(self) -> dict:
        """POST /tickle — keep the session alive."""
        return self._post("/tickle", {})

    def logout(self) -> bool:
        try:
            self._post("/logout", {})
            return True
        except Exception:
            return False

    def close(self) -> None:
        self.stop_tickle()
        self._session.close()

    # ── Authentication ────────────────────────────────────────────────────────

    def auth_status(self) -> dict:
        """
        GET /iserver/auth/status

        Returns dict with keys:
          authenticated (bool), competing (bool), connected (bool),
          message (str), MAC (str), serverInfo (dict)
        """
        return self._get("/iserver/auth/status")

    def reauthenticate(self) -> dict:
        """POST /iserver/reauthenticate — trigger re-auth without restarting gateway."""
        return self._post("/iserver/reauthenticate", {})

    def is_authenticated(self) -> bool:
        try:
            status = self.auth_status()
            return bool(status.get("authenticated"))
        except Exception:
            return False

    # ── Accounts ──────────────────────────────────────────────────────────────

    def get_accounts(self) -> list[str]:
        """GET /iserver/accounts — returns list of account IDs."""
        data = self._get("/iserver/accounts")
        if isinstance(data, dict):
            return data.get("accounts", [])
        if isinstance(data, list):
            return data
        return []

    def get_portfolio_accounts(self) -> list[dict]:
        """
        GET /portfolio/accounts

        Returns the list of portfolio-accessible accounts as raw dicts.
        Useful for verifying which account IDs are available for portfolio calls.
        """
        try:
            data = self._get("/portfolio/accounts")
            logger.info("IBKR portfolio/accounts response: %s", data)
            return data if isinstance(data, list) else []
        except Exception as exc:
            logger.warning("IBKR portfolio/accounts unavailable: %s", exc)
            return []

    def get_account_summary(self, account_id: str) -> dict:
        """
        GET /portfolio/{accountId}/summary

        IBKR CP returns lowercase keys with objects like:
          {"amount": 100000.0, "currency": "USD", "isNull": false, "value": "100000"}
        Each field's numeric value is extracted from "amount" then "value" then raw.
        Keys are preserved as-is (lowercase: netliquidation, totalcashvalue, etc.).
        """
        raw = self._get(f"/portfolio/{account_id}/summary")
        logger.info(
            "IBKR portfolio/%s/summary raw keys: %s",
            account_id,
            list(raw.keys()) if isinstance(raw, dict) else type(raw).__name__,
        )
        if not isinstance(raw, dict):
            logger.warning(
                "IBKR portfolio/%s/summary unexpected response type %s: %r",
                account_id, type(raw).__name__, raw,
            )
            return {}

        result: dict = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                # Standard IBKR CP format: {"amount": N, ...} or {"value": "N", ...}
                amt = v.get("amount")
                if amt is None:
                    amt = v.get("value")
                if amt is not None:
                    try:
                        result[k] = float(amt)
                        continue
                    except (TypeError, ValueError):
                        pass
                result[k] = v  # keep raw dict if extraction failed
            elif isinstance(v, (int, float)):
                result[k] = float(v)
            elif isinstance(v, str):
                try:
                    result[k] = float(v)
                except ValueError:
                    result[k] = v
            else:
                result[k] = v
        return result

    def get_account_pnl(self, account_id: str) -> dict:
        """GET /portfolio/{accountId}/summary — extracts P&L fields."""
        summary = self.get_account_summary(account_id)
        # IBKR CP uses lowercase keys; keep legacy uppercase as fallback
        return {
            "daily_pnl":      float(summary.get("dailypnl")      or summary.get("DailyPnL")      or 0),
            "unrealized_pnl": float(summary.get("unrealizedpnl") or summary.get("UnrealizedPnL") or 0),
            "realized_pnl":   float(summary.get("realizedpnl")   or summary.get("RealizedPnL")   or 0),
        }

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_positions(self, account_id: str, page: int = 0) -> list[dict]:
        """GET /portfolio/{accountId}/positions/{page}"""
        data = self._get(f"/portfolio/{account_id}/positions/{page}")
        if page == 0:
            logger.info("IBKR portfolio/%s/positions/0 raw response: %s items", account_id, len(data) if isinstance(data, list) else data)
        return data if isinstance(data, list) else []

    def get_all_positions(self, account_id: str) -> list[dict]:
        """Fetches all position pages until an empty page is returned."""
        all_pos: list[dict] = []
        for page in range(20):    # hard cap to avoid infinite loops
            page_data = self.get_positions(account_id, page)
            if not page_data:
                break
            all_pos.extend(page_data)
            if len(page_data) < 30:   # CP API returns up to 30 per page
                break
        return all_pos

    # ── Orders ────────────────────────────────────────────────────────────────

    def get_orders(self, force: bool = True) -> list[dict]:
        """
        GET /iserver/account/orders?force=true

        IBKR CP gateway behaviour: the first call after a new order triggers an
        internal subscription and often returns stale/empty data.  A second call
        with force=true returns the up-to-date list.  We always do two fetches
        when force=True so newly placed orders are visible immediately.
        """
        params = {"force": str(force).lower()}
        if force:
            self._get("/iserver/account/orders", params=params)  # prime the subscription
        data = self._get("/iserver/account/orders", params=params)
        if isinstance(data, dict):
            orders = data.get("orders", [])
            logger.info("IBKR get_orders: %d orders (force=%s)", len(orders), force)
            return orders
        return []

    def place_order(
        self,
        account_id: str,
        conid: int,
        side: str,
        order_type: str,
        quantity: float,
        limit_price: float | None = None,
        tif: str = TIF_DAY,
        outside_rth: bool = False,
    ) -> dict:
        """
        POST /iserver/account/{accountId}/orders

        IBKR may return a warnings/questions list.  This method handles the
        confirmation step automatically (replies 'confirmed: true' to all).

        Returns the final order confirmation dict.
        """
        ibkr_type = ORDER_TYPE_MAP.get(order_type.lower(), "MKT")
        body: dict[str, Any] = {
            "acctId":     account_id,
            "conid":      conid,
            "orderType":  ibkr_type,
            "side":       side.upper(),
            "quantity":   quantity,
            "tif":        tif,
            "outsideRTH": outside_rth,
        }
        if limit_price is not None and ibkr_type in ("LMT", "STPLMT"):
            body["price"] = limit_price

        response = self._post(f"/iserver/account/{account_id}/orders", {"orders": [body]})

        # Handle the reply/confirmation round-trip
        return self._resolve_order_reply(response)

    def _resolve_order_reply(self, response: Any, max_rounds: int = 3) -> dict:
        """
        IBKR CP API may return a list of questions that must be replied to
        before the order is actually submitted.

        Format: [{"id": "...", "message": ["Warning: ..."]}]
        """
        for _ in range(max_rounds):
            if isinstance(response, list):
                if not response:
                    return {}
                first = response[0]
                # If 'id' field present → this is a question, reply to it
                if "id" in first and "orderId" not in first:
                    reply_id = first["id"]
                    response = self._post(f"/iserver/reply/{reply_id}", {"confirmed": True})
                    continue
                # Already a confirmed order (has orderId)
                return first if isinstance(first, dict) else {}
            if isinstance(response, dict):
                if "id" in response and "orderId" not in response:
                    reply_id = response["id"]
                    response = self._post(f"/iserver/reply/{reply_id}", {"confirmed": True})
                    continue
                return response
        return response if isinstance(response, dict) else {}

    def search_contracts(self, symbol: str, name: bool = False) -> list[dict]:
        """
        GET /iserver/secdef/search?symbol=...&name=...

        Returns the raw IBKR contract search list for conid resolution.
        Each entry has conid, companyName, symbol, description, sections[].
        """
        params = {"symbol": symbol, "name": str(name).lower()}
        data = self._get("/iserver/secdef/search", params=params)
        logger.info(
            "IBKR secdef/search symbol=%s: %d results",
            symbol, len(data) if isinstance(data, list) else 0,
        )
        return data if isinstance(data, list) else []

    def place_order_raw(self, account_id: str, orders: list[dict]) -> Any:
        """
        POST /iserver/account/{accountId}/orders — raw, no auto-confirmation.

        Returns the gateway response as-is, which may be:
          - A confirmation prompt list: [{"id": "...", "message": [...]}]
          - An order result list:       [{"orderId": ..., "orderStatus": "..."}]

        The caller is responsible for handling the confirmation round-trip.
        Use confirm_order_reply() to acknowledge each warning.
        """
        logger.info("IBKR place_order_raw account=%s orders=%s", account_id, orders)
        response = self._post(f"/iserver/account/{account_id}/orders", {"orders": orders})
        logger.info("IBKR place_order_raw response: %s", response)
        return response

    def confirm_order_reply(self, reply_id: str) -> Any:
        """
        POST /iserver/reply/{replyId} body={"confirmed": true}

        Acknowledges an IBKR order warning or question.
        May return another confirmation prompt or the final order result.
        """
        logger.info("IBKR confirm_order_reply id=%s", reply_id)
        response = self._post(f"/iserver/reply/{reply_id}", {"confirmed": True})
        logger.info("IBKR confirm_order_reply response: %s", response)
        return response

    def cancel_order(self, account_id: str, order_id: str) -> dict:
        """DELETE /iserver/account/{accountId}/order/{orderId}"""
        return self._delete(f"/iserver/account/{account_id}/order/{order_id}")

    # ── Market data ───────────────────────────────────────────────────────────

    def resolve_conid(self, symbol: str) -> int | None:
        """
        GET /iserver/secdef/search?symbol={symbol}

        Resolves a ticker symbol to an IBKR contract ID (conid).
        Result is cached in memory.
        """
        with self._lock:
            if symbol in self._conid_cache:
                return self._conid_cache[symbol]

        try:
            data = self._get("/iserver/secdef/search", params={"symbol": symbol})
        except IBKRClientError:
            return None

        if not isinstance(data, list) or not data:
            return None

        # Pick the first STK (stock) result, fall back to first result
        for item in data:
            sections = item.get("sections", [])
            for sec in sections:
                if sec.get("secType") == "STK":
                    conid = int(item.get("conid", 0))
                    if conid:
                        with self._lock:
                            self._conid_cache[symbol] = conid
                        return conid

        conid = int(data[0].get("conid", 0)) if data else None
        if conid:
            with self._lock:
                self._conid_cache[symbol] = conid
        return conid

    def get_market_snapshot(self, conids: list[int], fields: list[str] | None = None) -> list[dict]:
        """
        GET /iserver/marketdata/snapshot?conids={...}&fields={...}

        Note: IBKR requires two calls — the first request starts the
        subscription, the second call (after ~1s) returns populated data.
        """
        if not conids:
            return []
        fields_str = ",".join(fields or [_FIELD_LAST_PRICE, _FIELD_BID, _FIELD_ASK])
        conids_str = ",".join(str(c) for c in conids)
        params = {"conids": conids_str, "fields": fields_str}

        # First call — starts the stream
        self._get("/iserver/marketdata/snapshot", params=params)
        time.sleep(1.2)
        # Second call — returns populated data
        return self._get("/iserver/marketdata/snapshot", params=params) or []

    def get_last_price(self, symbol: str) -> float | None:
        """Convenience: resolve symbol and fetch last price."""
        conid = self.resolve_conid(symbol)
        if not conid:
            return None
        snapshots = self.get_market_snapshot([conid])
        for snap in snapshots:
            raw = snap.get(_FIELD_LAST_PRICE) or snap.get("31")
            if raw is not None:
                try:
                    return float(str(raw).replace("C", "").replace("H", ""))
                except (ValueError, TypeError):
                    pass
        return None

    # ── Health ────────────────────────────────────────────────────────────────

    def health(self) -> dict:
        """Comprehensive health check — returns a dict suitable for an API response."""
        reachable = False
        authenticated = False
        accounts: list[str] = []
        error = ""

        try:
            status = self.auth_status()
            reachable = True
            authenticated = bool(status.get("authenticated"))
            if authenticated:
                accounts = self.get_accounts()
                logger.info("IBKR iserver/accounts: %s", accounts)
                self.get_portfolio_accounts()  # logs raw response for diagnostics
        except IBKRClientError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"Gateway unreachable: {exc}"

        return {
            "gateway_url":   self._base,
            "reachable":     reachable,
            "authenticated": authenticated,
            "accounts":      accounts,
            "paper_only":    True,
            "error":         error,
        }

    # ── HTTP helpers ──────────────────────────────────────────────────────────

    def _get(self, path: str, params: dict | None = None) -> Any:
        url = self._base + path
        try:
            resp = self._session.get(url, params=params)
        except httpx.RequestError as exc:
            raise IBKRClientError(f"GET {path} failed: {exc}") from exc
        return self._parse(resp, "GET", path)

    def _post(self, path: str, body: dict) -> Any:
        url = self._base + path
        try:
            resp = self._session.post(url, json=body)
        except httpx.RequestError as exc:
            raise IBKRClientError(f"POST {path} failed: {exc}") from exc
        return self._parse(resp, "POST", path)

    def _delete(self, path: str) -> Any:
        url = self._base + path
        try:
            resp = self._session.delete(url)
        except httpx.RequestError as exc:
            raise IBKRClientError(f"DELETE {path} failed: {exc}") from exc
        return self._parse(resp, "DELETE", path)

    def _parse(self, resp: httpx.Response, method: str, path: str) -> Any:
        if resp.status_code == 401:
            raise IBKRAuthError(f"Not authenticated — start the Client Portal Gateway and log in")
        if resp.status_code >= 400:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text
            raise IBKRClientError(
                f"{method} {path} returned {resp.status_code}: {detail}"
            )
        if not resp.content:
            return {}
        try:
            return resp.json()
        except Exception:
            return resp.text
