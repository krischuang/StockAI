"""
IBKRTwsPaperBroker — BaseBroker backed by IB Gateway's TWS socket API.

Paper accounts only: the account_id MUST start with 'DU' and account_type
must be 'paper' (both enforced by IBKRSecrets.validate()). The underlying
IBKRTwsClient owns the connection and reconnects automatically; when the
gateway is offline or waiting for login/2FA every order attempt returns a
REJECTED order (never an exception mid-pipeline) and is logged.

Order-submission master switch: ibkr_paper_trading_enabled() —
IBKR_PAPER_TRADING_ENABLED=true is required for any order to leave this
process. Read-only calls (account, positions, prices) work regardless, so
analysis-only mode keeps functioning while trading is disabled.
"""

from __future__ import annotations

import logging

from ....core.timeutils import now_syd_iso
from ..base import (
    Account,
    BaseBroker,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from .secrets import IBKRSecrets, ibkr_paper_trading_enabled, load_secrets
from .tws_client import IBKRTwsClient, IBKRTwsError, TwsConnectionState

logger = logging.getLogger(__name__)

# TWS order status → internal OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "PendingSubmit":   OrderStatus.PENDING,
    "PendingCancel":   OrderStatus.PENDING,
    "PreSubmitted":    OrderStatus.PENDING,
    "Submitted":       OrderStatus.PENDING,
    "Filled":          OrderStatus.FILLED,
    "Cancelled":       OrderStatus.CANCELLED,
    "ApiCancelled":    OrderStatus.CANCELLED,
    "Inactive":        OrderStatus.REJECTED,
}


class IBKRTwsPaperBroker(BaseBroker):
    """
    BaseBroker over IBKRTwsClient (IB Gateway, paper port).

    Parameters
    ──────────
    secrets     IBKRSecrets (or None → load from env/AWS/file)
    client      pre-built IBKRTwsClient (test seam); default builds one
    auto_start  start the connection supervisor thread on construction
    """

    def __init__(
        self,
        secrets: IBKRSecrets | None = None,
        client: IBKRTwsClient | None = None,
        auto_start: bool = True,
    ) -> None:
        self._secrets = secrets or load_secrets()
        self._secrets.validate()      # raises unless a DU* paper account
        self._account_id = self._secrets.account_id
        self._client = client or IBKRTwsClient(self._secrets)
        if auto_start:
            self._client.start()

    # ── Lifecycle / health ────────────────────────────────────────────────────

    def close(self) -> None:
        self._client.stop()

    def is_connected(self) -> bool:
        return self._client.is_connected()

    def connection_state(self) -> TwsConnectionState:
        return self._client.state

    def health(self) -> dict:
        h = self._client.health()
        h["trading_enabled"] = ibkr_paper_trading_enabled()
        return h

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account(self) -> Account:
        summary = self._client.get_account_summary()

        def _f(*keys: str) -> float:
            for k in keys:
                v = summary.get(k)
                if isinstance(v, (int, float)):
                    return float(v)
            return 0.0

        equity = _f("netliquidation")
        cash = _f("totalcashvalue", "settledcash")
        buying_power = _f("buyingpower", "availablefunds") or cash
        positions = self._client.get_positions()
        return Account(
            broker="ibkr_paper_tws",
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            num_positions=len(positions),
            currency="USD",
        )

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_all_positions(self) -> list[Position]:
        out: list[Position] = []
        for p in self._client.get_positions():
            if not p.get("quantity"):
                continue
            cost_basis = abs(p["avg_cost"] * p["quantity"]) or 1e-9
            out.append(Position(
                symbol=p["symbol"],
                quantity=p["quantity"],
                avg_cost=p["avg_cost"],
                market_value=p["market_value"],
                unrealised_pnl=p["unrealized_pnl"],
                unrealised_pnl_pct=p["unrealized_pnl"] / cost_basis,
            ))
        return out

    def get_position(self, symbol: str) -> Position | None:
        sym = symbol.upper()
        for p in self.get_all_positions():
            if p.symbol == sym:
                return p
        return None

    # ── Orders ────────────────────────────────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
    ) -> Order:
        if not ibkr_paper_trading_enabled():
            return self._rejected(
                symbol, side, order_type, quantity, limit_price, stop_price,
                "IBKR order submission disabled — set IBKR_PAPER_TRADING_ENABLED=true to enable",
            )
        if not self._client.is_connected():
            return self._rejected(
                symbol, side, order_type, quantity, limit_price, stop_price,
                f"IB Gateway not connected (state={self._client.state.value}) — order not sent",
            )
        if order_type not in (OrderType.MARKET, OrderType.LIMIT):
            return self._rejected(
                symbol, side, order_type, quantity, limit_price, stop_price,
                f"order type {order_type.value!r} not supported on the TWS paper path",
            )

        try:
            result = self._client.place_order(
                symbol=symbol,
                side="BUY" if side == OrderSide.BUY else "SELL",
                quantity=quantity,
                order_type=order_type.value,
                limit_price=limit_price,
            )
        except IBKRTwsError as exc:
            return self._rejected(symbol, side, order_type, quantity,
                                  limit_price, stop_price, str(exc))

        status = _STATUS_MAP.get(result.get("status", ""), OrderStatus.PENDING)
        order = Order(
            order_id=result.get("order_id", ""),
            symbol=symbol.upper(),
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            status=status,
            filled_quantity=float(result.get("filled", 0)),
            avg_fill_price=float(result.get("avg_price", 0)),
            submitted_at=now_syd_iso(),
            notes=str(result.get("text", "")),
        )
        logger.info(
            "IBKR TWS paper order %s: %s %s %g → %s",
            order.order_id, side.value.upper(), symbol.upper(), quantity, status.value,
        )
        return order

    def cancel_order(self, order_id: str) -> bool:
        try:
            return self._client.cancel_order(order_id)
        except IBKRTwsError as exc:
            logger.warning("IBKR TWS cancel_order %s failed: %s", order_id, exc)
            return False

    def cancel_all_orders(self) -> int:
        cancelled = 0
        for o in self.get_open_orders():
            if self.cancel_order(o.order_id):
                cancelled += 1
        return cancelled

    def get_open_orders(self) -> list[Order]:
        try:
            raw = self._client.get_open_orders()
        except IBKRTwsError:
            return []
        return [
            o for o in (self._parse_order(r) for r in raw)
            if o.status in (OrderStatus.PENDING, OrderStatus.PARTIAL)
        ]

    def get_order(self, order_id: str) -> Order | None:
        try:
            raw = self._client.get_open_orders()
        except IBKRTwsError:
            return None
        for r in raw:
            if str(r.get("order_id")) == str(order_id):
                return self._parse_order(r)
        return None

    def _parse_order(self, raw: dict) -> Order:
        side = OrderSide.BUY if str(raw.get("side", "BUY")).upper() == "BUY" else OrderSide.SELL
        otype = OrderType.LIMIT if str(raw.get("order_type", "MKT")).upper() == "LMT" else OrderType.MARKET
        return Order(
            order_id=str(raw.get("order_id", "")),
            symbol=str(raw.get("symbol", "")).upper(),
            side=side,
            order_type=otype,
            quantity=float(raw.get("quantity", 0) or 0),
            limit_price=raw.get("limit_price"),
            stop_price=None,
            status=_STATUS_MAP.get(str(raw.get("status", "")), OrderStatus.PENDING),
            filled_quantity=float(raw.get("filled", 0) or 0),
            avg_fill_price=float(raw.get("avg_price", 0) or 0),
        )

    # ── Market data ───────────────────────────────────────────────────────────

    def get_latest_price(self, symbol: str) -> float | None:
        try:
            return self._client.get_last_price(symbol)
        except IBKRTwsError as exc:
            logger.warning("IBKR TWS get_latest_price %s failed: %s", symbol, exc)
            return None

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _rejected(
        symbol: str, side: OrderSide, order_type: OrderType,
        quantity: float, limit_price: float | None, stop_price: float | None,
        reason: str,
    ) -> Order:
        logger.warning(
            "IBKR TWS order rejected pre-flight — %s %s %g: %s",
            side.value.upper(), symbol.upper(), quantity, reason,
        )
        return Order(
            order_id="",
            symbol=symbol.upper(),
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            status=OrderStatus.REJECTED,
            notes=reason,
            submitted_at=now_syd_iso(),
        )
