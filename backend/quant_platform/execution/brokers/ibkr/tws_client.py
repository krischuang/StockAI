"""
IBKRTwsClient — connection manager for IB Gateway's TWS socket API (paper port).

Runs an asyncio event loop in a dedicated daemon thread that owns a single
`ib_async.IB` instance; every public method is a synchronous, thread-safe
façade. A supervisor coroutine keeps the connection alive:

  ┌──────────────┐  connect ok   ┌───────────┐   socket drop   ┌──────────────┐
  │ CONNECTING   ├──────────────▶│ CONNECTED │────────────────▶│ DISCONNECTED │
  └──────▲───────┘               └───────────┘                 └──────┬───────┘
         │        TCP open but API handshake times out                │
         │        (gateway up, login/2FA pending)                     │
         │       ┌───────────────┐                                    │
         ├───────┤ AUTH_REQUIRED │                                    │
         │       └───────────────┘                                    │
         └──────────────── exponential-backoff retry ◀────────────────┘

State semantics (surfaced via health() and /api/ibkr/status):
  CONNECTED       API session established with IB Gateway
  AUTH_REQUIRED   the gateway's TCP port answers but the API handshake fails —
                  IB Gateway is running but not logged in (2FA approval
                  pending, login dialog, or daily IBC restart in progress).
                  We never bypass 2FA; we simply wait and surface the state.
  DISCONNECTED    gateway unreachable (container down / port closed)
  NOT_CONFIGURED  no account id / endpoint configured

While the state is anything but CONNECTED, callers (broker/pipeline layers)
must not submit orders — they check is_authenticated(), same contract as the
Client Portal client. Reconnection is automatic with exponential backoff and
every attempt is logged.

The ib_async import is lazy so the module (and its tests, which inject a mock
IB factory) works without the package installed.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import threading
import time
from enum import Enum
from typing import Any, Callable

from .secrets import IBKRSecrets, load_secrets

logger = logging.getLogger(__name__)


class TwsConnectionState(str, Enum):
    NOT_CONFIGURED = "NOT_CONFIGURED"
    CONNECTING     = "CONNECTING"
    CONNECTED      = "CONNECTED"
    DISCONNECTED   = "DISCONNECTED"
    AUTH_REQUIRED  = "AUTH_REQUIRED"


class IBKRTwsError(Exception):
    """Raised when a TWS API call fails or the gateway is not connected."""


def _default_ib_factory() -> Any:
    from ib_async import IB
    return IB()


class IBKRTwsClient:
    """
    Thread-safe synchronous wrapper around one ib_async.IB connection.

    Parameters
    ──────────
    secrets                 IBKRSecrets (or None → load from env/AWS/file)
    ib_factory              callable returning an IB-like object (test seam)
    reconnect_initial_delay first retry delay in seconds (doubles per attempt)
    reconnect_max_delay     backoff ceiling in seconds
    connect_timeout         API handshake timeout in seconds
    """

    _POLL_INTERVAL = 5.0        # connected-state liveness check cadence

    def __init__(
        self,
        secrets: IBKRSecrets | None = None,
        ib_factory: Callable[[], Any] | None = None,
        reconnect_initial_delay: float = 5.0,
        reconnect_max_delay: float = 300.0,
        connect_timeout: float = 15.0,
    ) -> None:
        self._secrets = secrets or load_secrets()
        self._ib_factory = ib_factory or _default_ib_factory
        self._reconnect_initial_delay = reconnect_initial_delay
        self._reconnect_max_delay = reconnect_max_delay
        self._connect_timeout = connect_timeout

        self._ib: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._started = False

        self._state = TwsConnectionState.DISCONNECTED
        self._state_lock = threading.Lock()
        self._last_error: str = ""
        self._last_connected_at: str = ""
        self._reconnect_attempts: int = 0
        self._transitions: list[dict] = []      # bounded ring of state changes

        if not self._secrets.account_id:
            self._set_state(TwsConnectionState.NOT_CONFIGURED, "IBKR account id not configured")

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def account_id(self) -> str:
        return self._secrets.account_id

    @property
    def state(self) -> TwsConnectionState:
        with self._state_lock:
            return self._state

    @property
    def last_error(self) -> str:
        with self._state_lock:
            return self._last_error

    @property
    def reconnect_attempts(self) -> int:
        with self._state_lock:
            return self._reconnect_attempts

    def _set_state(self, state: TwsConnectionState, error: str = "") -> None:
        with self._state_lock:
            if state == self._state and error == self._last_error:
                return
            prev = self._state
            self._state = state
            self._last_error = error
            self._transitions.append({
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "from": prev.value, "to": state.value, "error": error,
            })
            del self._transitions[:-20]
        log = logger.warning if state != TwsConnectionState.CONNECTED else logger.info
        log("IBKR TWS connection state: %s → %s%s",
            prev.value, state.value, f" ({error})" if error else "")

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the connection-owner thread and the reconnect supervisor."""
        if self._started:
            return
        if self.state == TwsConnectionState.NOT_CONFIGURED:
            logger.warning("IBKR TWS client not started — not configured")
            return
        self._started = True
        self._stop_event.clear()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._thread_main, daemon=True, name="ibkr-tws-client",
        )
        self._thread.start()
        logger.info(
            "IBKR TWS client started — host=%s port=%s clientId=%s account=%s",
            self._secrets.tws_host, self._secrets.tws_port,
            self._secrets.client_id, self._secrets.account_id,
        )

    def _thread_main(self) -> None:
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._supervisor())
        except Exception:
            logger.exception("IBKR TWS supervisor crashed")
        finally:
            try:
                self._loop.close()
            except Exception:
                pass

    def stop(self) -> None:
        """Disconnect and stop the owner thread."""
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=10)
        self._started = False
        self._set_state(TwsConnectionState.DISCONNECTED, "stopped")
        logger.info("IBKR TWS client stopped")

    close = stop

    # ── Supervisor (runs inside the owner thread's loop) ──────────────────────

    async def _supervisor(self) -> None:
        delay = self._reconnect_initial_delay
        while not self._stop_event.is_set():
            if self._ib is not None and self._ib.isConnected():
                delay = self._reconnect_initial_delay
                await asyncio.sleep(self._POLL_INTERVAL)
                if not self._ib.isConnected() and not self._stop_event.is_set():
                    self._set_state(
                        TwsConnectionState.DISCONNECTED,
                        "socket connection to IB Gateway lost",
                    )
                continue

            connected = await self._connect_once()
            if connected:
                delay = self._reconnect_initial_delay
                continue

            with self._state_lock:
                self._reconnect_attempts += 1
                attempt = self._reconnect_attempts
            logger.warning(
                "IBKR TWS reconnect attempt %d failed (state=%s) — retrying in %.0fs",
                attempt, self.state.value, delay,
            )
            # interruptible backoff sleep
            slept = 0.0
            while slept < delay and not self._stop_event.is_set():
                await asyncio.sleep(min(1.0, delay - slept))
                slept += 1.0
            delay = min(delay * 2, self._reconnect_max_delay)

        if self._ib is not None and self._ib.isConnected():
            try:
                self._ib.disconnect()
            except Exception:
                pass

    async def _connect_once(self) -> bool:
        host, port = self._secrets.tws_host, int(self._secrets.tws_port)
        self._set_state(TwsConnectionState.CONNECTING)
        if self._ib is None:
            self._ib = self._ib_factory()
        try:
            await asyncio.wait_for(
                self._ib.connectAsync(
                    host=host, port=port,
                    clientId=int(self._secrets.client_id),
                    account=self._secrets.account_id,
                ),
                timeout=self._connect_timeout,
            )
        except (ConnectionRefusedError, ConnectionResetError, OSError) as exc:
            self._set_state(
                TwsConnectionState.DISCONNECTED,
                f"IB Gateway unreachable at {host}:{port}: {exc}",
            )
            return False
        except asyncio.TimeoutError:
            # The API handshake stalled. If the TCP port itself answers, the
            # gateway process is up but not accepting API sessions — i.e. it
            # is waiting for login / 2FA approval. We never bypass 2FA: we
            # surface AUTH_REQUIRED and keep retrying until a human approves.
            if self._tcp_port_open(host, port):
                self._set_state(
                    TwsConnectionState.AUTH_REQUIRED,
                    "IB Gateway reachable but API handshake timed out — "
                    "login or 2FA approval pending",
                )
            else:
                self._set_state(
                    TwsConnectionState.DISCONNECTED,
                    f"connect to {host}:{port} timed out",
                )
            return False
        except Exception as exc:
            self._set_state(TwsConnectionState.DISCONNECTED, f"connect failed: {exc}")
            return False

        # Verify our paper account is actually available on this session.
        try:
            managed = list(self._ib.managedAccounts() or [])
        except Exception:
            managed = []
        if managed and self._secrets.account_id not in managed:
            self._set_state(
                TwsConnectionState.AUTH_REQUIRED,
                f"account {self._secrets.account_id} not in managed accounts {managed} — "
                "wrong login or live session",
            )
            try:
                self._ib.disconnect()
            except Exception:
                pass
            return False

        with self._state_lock:
            self._reconnect_attempts = 0
            self._last_connected_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._set_state(TwsConnectionState.CONNECTED)
        logger.info(
            "IBKR TWS connected — %s:%s clientId=%s managed_accounts=%s",
            host, port, self._secrets.client_id, managed,
        )
        return True

    @staticmethod
    def _tcp_port_open(host: str, port: int, timeout: float = 3.0) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    # ── Sync façade plumbing ──────────────────────────────────────────────────

    def _run(self, coro: Any, timeout: float = 30.0) -> Any:
        if self._loop is None or not self._started:
            raise IBKRTwsError("TWS client not started")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except asyncio.TimeoutError as exc:
            future.cancel()
            raise IBKRTwsError(f"TWS call timed out after {timeout}s") from exc

    def _require_connected(self) -> None:
        if self.state != TwsConnectionState.CONNECTED:
            raise IBKRTwsError(
                f"not connected to IB Gateway (state={self.state.value}"
                f"{': ' + self.last_error if self.last_error else ''})"
            )

    # ── Health ────────────────────────────────────────────────────────────────

    def is_connected(self) -> bool:
        return self.state == TwsConnectionState.CONNECTED

    def is_authenticated(self) -> bool:
        """Same contract as the CP client: True only when orders could flow."""
        return self.is_connected()

    def health(self) -> dict:
        with self._state_lock:
            state = self._state
            return {
                "api_mode":           "tws",
                "state":              state.value,
                "reachable":          state in (TwsConnectionState.CONNECTED,
                                                TwsConnectionState.AUTH_REQUIRED),
                "authenticated":      state == TwsConnectionState.CONNECTED,
                "host":               self._secrets.tws_host,
                "port":               int(self._secrets.tws_port),
                "client_id":          int(self._secrets.client_id),
                "accounts":           [self._secrets.account_id] if state == TwsConnectionState.CONNECTED else [],
                "paper_only":         True,
                "last_connected_at":  self._last_connected_at or None,
                "reconnect_attempts": self._reconnect_attempts,
                "recent_transitions": list(self._transitions[-5:]),
                "error":              self._last_error,
            }

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account_summary(self) -> dict:
        """Numeric account summary keyed by lowercase IBKR tag names, matching
        the shape the CP client returns (netliquidation, totalcashvalue, …)."""
        self._require_connected()
        rows = self._run(self._ib.accountSummaryAsync(self._secrets.account_id))
        summary: dict = {}
        for row in rows or []:
            try:
                summary[str(row.tag).lower()] = float(row.value)
            except (TypeError, ValueError):
                summary[str(row.tag).lower()] = row.value
        logger.info(
            "IBKR TWS account summary synced — account=%s equity=%s cash=%s",
            self._secrets.account_id,
            summary.get("netliquidation"), summary.get("totalcashvalue"),
        )
        return summary

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_positions(self) -> list[dict]:
        """Positions for the configured paper account, normalised to dicts with
        symbol/quantity/avg_cost/market_value/unrealized_pnl."""
        self._require_connected()

        async def _fetch() -> list[dict]:
            out: list[dict] = []
            # Portfolio items carry market value + unrealised PnL; positions()
            # is the fallback when the portfolio cache is not primed.
            items = []
            try:
                items = self._ib.portfolio(self._secrets.account_id)
            except Exception:
                items = []
            if items:
                for it in items:
                    out.append({
                        "symbol":         str(getattr(it.contract, "symbol", "")).upper(),
                        "quantity":       float(it.position),
                        "avg_cost":       float(it.averageCost),
                        "market_value":   float(it.marketValue),
                        "unrealized_pnl": float(it.unrealizedPNL),
                    })
                return out
            for pos in await self._ib.reqPositionsAsync():
                if pos.account != self._secrets.account_id:
                    continue
                qty = float(pos.position)
                avg = float(pos.avgCost)
                out.append({
                    "symbol":         str(getattr(pos.contract, "symbol", "")).upper(),
                    "quantity":       qty,
                    "avg_cost":       avg,
                    "market_value":   qty * avg,     # no live mark without mkt data
                    "unrealized_pnl": 0.0,
                })
            return out

        return self._run(_fetch())

    # ── Orders ────────────────────────────────────────────────────────────────

    async def _qualify(self, symbol: str) -> Any:
        from ib_async import Stock
        contracts = await self._ib.qualifyContractsAsync(
            Stock(symbol.upper(), "SMART", "USD")
        )
        if not contracts:
            raise IBKRTwsError(f"could not qualify contract for symbol {symbol!r}")
        return contracts[0]

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        limit_price: float | None = None,
        settle_timeout: float = 5.0,
    ) -> dict:
        """Place a stock order on the paper account. Returns a dict with
        order_id/status/filled/avg_price/text. Never silently retries."""
        self._require_connected()

        async def _place() -> dict:
            from ib_async import LimitOrder, MarketOrder
            contract = await self._qualify(symbol)
            action = side.upper()
            if order_type.lower() == "limit":
                if limit_price is None:
                    raise IBKRTwsError("limit order requires limit_price")
                order = LimitOrder(action, quantity, limit_price)
            else:
                order = MarketOrder(action, quantity)
            order.account = self._secrets.account_id
            trade = self._ib.placeOrder(contract, order)
            logger.info(
                "IBKR TWS order submitted — %s %s %g %s (account=%s orderId=%s)",
                action, symbol.upper(), quantity, order_type,
                self._secrets.account_id, trade.order.orderId,
            )
            deadline = self._loop.time() + settle_timeout
            while self._loop.time() < deadline:
                status = trade.orderStatus.status
                if status in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
                    break
                await asyncio.sleep(0.25)
            status = trade.orderStatus.status
            if status in ("Cancelled", "ApiCancelled", "Inactive"):
                reason = "; ".join(
                    getattr(e, "message", str(e)) for e in (trade.log or [])
                    if getattr(e, "errorCode", 0)
                ) or f"order {status}"
                logger.warning(
                    "IBKR TWS order rejected — %s %s %g: %s",
                    action, symbol.upper(), quantity, reason,
                )
            return {
                "order_id":  str(trade.order.orderId),
                "status":    status,
                "filled":    float(trade.orderStatus.filled or 0),
                "avg_price": float(trade.orderStatus.avgFillPrice or 0),
                "text":      str(trade.orderStatus.status),
            }

        return self._run(_place(), timeout=settle_timeout + 30.0)

    def get_open_orders(self) -> list[dict]:
        self._require_connected()

        async def _fetch() -> list[dict]:
            trades = await self._ib.reqOpenOrdersAsync()
            out: list[dict] = []
            for t in trades or []:
                out.append({
                    "order_id":   str(t.order.orderId),
                    "symbol":     str(getattr(t.contract, "symbol", "")).upper(),
                    "side":       str(t.order.action).upper(),
                    "order_type": str(t.order.orderType),
                    "quantity":   float(t.order.totalQuantity),
                    "limit_price": float(t.order.lmtPrice or 0) or None,
                    "status":     str(t.orderStatus.status),
                    "filled":     float(t.orderStatus.filled or 0),
                    "avg_price":  float(t.orderStatus.avgFillPrice or 0),
                })
            return out

        return self._run(_fetch())

    def cancel_order(self, order_id: str) -> bool:
        self._require_connected()

        async def _cancel() -> bool:
            for t in self._ib.openTrades() or []:
                if str(t.order.orderId) == str(order_id):
                    self._ib.cancelOrder(t.order)
                    logger.info("IBKR TWS cancel requested for order %s", order_id)
                    return True
            return False

        return self._run(_cancel())

    # ── Market data ───────────────────────────────────────────────────────────

    def get_last_price(self, symbol: str) -> float | None:
        self._require_connected()

        async def _fetch() -> float | None:
            import math
            contract = await self._qualify(symbol)
            try:
                # Delayed data (type 3) is available on paper accounts without
                # a live market-data subscription.
                self._ib.reqMarketDataType(3)
            except Exception:
                pass
            tickers = await self._ib.reqTickersAsync(contract)
            for t in tickers or []:
                for price in (t.marketPrice(), t.last, t.close):
                    try:
                        p = float(price)
                    except (TypeError, ValueError):
                        continue
                    if p > 0 and not math.isnan(p):
                        return p
            return None

        try:
            return self._run(_fetch())
        except IBKRTwsError:
            raise
        except Exception as exc:
            logger.warning("IBKR TWS get_last_price(%s) failed: %s", symbol, exc)
            return None
