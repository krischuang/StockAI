"""
IBKRPaperBroker — BaseBroker implementation backed by the IBKR Client Portal Gateway.

Paper accounts only.  The account_id MUST start with 'DU' (IBKR's paper
account prefix).  Any attempt to use a live account (prefix 'U') raises
immediately.

Order lifecycle at IBKR:
  place_order()  → returns PENDING order (gateway submission is async)
  get_order()    → poll for fill
  get_open_orders() → all pending/partial orders this session

IBKR CP API quirks handled here:
  - Symbol → conid resolution + in-memory cache
  - Two-call market-data snapshot pattern (subscribe then fetch)
  - Automatic order-reply confirmation round-trip
  - Self-signed SSL certificate (ssl_verify=False)
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

from ..base import (
    Account,
    BaseBroker,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from .client import IBKRClient, IBKRClientError
from .secrets import IBKRSecrets, load_secrets

logger = logging.getLogger(__name__)

# IBKR order status → internal OrderStatus mapping
_STATUS_MAP: dict[str, OrderStatus] = {
    "PreSubmitted":    OrderStatus.PENDING,
    "Submitted":       OrderStatus.PENDING,
    "Filled":          OrderStatus.FILLED,
    "PartiallyFilled": OrderStatus.PARTIAL,
    "Cancelled":       OrderStatus.CANCELLED,
    "Inactive":        OrderStatus.CANCELLED,
    "ApiCancelled":    OrderStatus.CANCELLED,
}


class IBKRPaperBroker(BaseBroker):
    """
    BaseBroker backed by the IBKR Client Portal Gateway in paper-trading mode.

    Parameters
    ──────────
    secrets     IBKRSecrets instance (or None → load from env / secrets file)
    auto_start  If True, start the keepalive thread on construction
    """

    def __init__(
        self,
        secrets: IBKRSecrets | None = None,
        auto_start: bool = True,
    ) -> None:
        self._secrets = secrets or load_secrets()
        self._secrets.validate()       # raises if account_id is empty or not DU*
        self._account_id = self._secrets.account_id
        self._client = IBKRClient(self._secrets)
        if auto_start:
            self._client.start_tickle()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self) -> None:
        self._client.stop_tickle()
        self._client.close()

    def is_connected(self) -> bool:
        return self._client.is_authenticated()

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account(self) -> Account:
        summary = self._client.get_account_summary(self._account_id)
        logger.info(
            "IBKR get_account (account=%s) parsed summary keys: %s",
            self._account_id,
            [k for k, v in summary.items() if isinstance(v, (int, float))],
        )

        def _f(val: object) -> float:
            try:
                return float(val) if val is not None else 0.0
            except (TypeError, ValueError):
                return 0.0

        # IBKR CP returns lowercase keys; keep mixed-case as legacy fallback
        equity = _f(
            summary.get("netliquidation")
            or summary.get("netliquidationvalue")
            or summary.get("NetLiquidationValue")
        )
        cash = _f(
            summary.get("totalcashvalue")
            or summary.get("settledcash")
            or summary.get("TotalCashValue")
        )
        buying_power = _f(
            summary.get("buyingpower")
            or summary.get("availablefunds")
            or summary.get("BuyingPower")
            or cash
        ) or cash

        positions = self._client.get_all_positions(self._account_id)
        return Account(
            broker="ibkr_paper",
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            num_positions=len(positions),
            currency="USD",
        )

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_all_positions(self) -> list[Position]:
        raw = self._client.get_all_positions(self._account_id)
        return [self._parse_position(p) for p in raw if p.get("position", 0) != 0]

    def get_position(self, symbol: str) -> Position | None:
        positions = self.get_all_positions()
        sym_upper = symbol.upper()
        for p in positions:
            if p.symbol == sym_upper:
                return p
        return None

    def _parse_position(self, raw: dict) -> Position:
        symbol    = str(raw.get("contractDesc", raw.get("ticker", ""))).split()[0].upper()
        qty       = float(raw.get("position", 0) or 0)
        avg_cost  = float(raw.get("avgCost", 0) or 0)
        mkt_price = float(raw.get("mktPrice", avg_cost) or avg_cost)
        mkt_value = float(raw.get("mktValue", mkt_price * qty) or mkt_price * qty)
        unreal_pnl = float(raw.get("unrealizedPnl", 0) or 0)
        cost_basis = avg_cost * abs(qty) or 1e-9
        return Position(
            symbol=symbol,
            quantity=qty,
            avg_cost=avg_cost,
            market_value=mkt_value,
            unrealised_pnl=unreal_pnl,
            unrealised_pnl_pct=unreal_pnl / cost_basis,
        )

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
        # Resolve symbol → conid
        conid = self._client.resolve_conid(symbol)
        if not conid:
            return self._rejected(symbol, side, order_type, quantity,
                                  limit_price, stop_price,
                                  f"Could not resolve '{symbol}' to an IBKR contract ID")

        ibkr_side = "BUY" if side == OrderSide.BUY else "SELL"
        price_arg = limit_price if order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT) else None
        stop_arg  = stop_price  if order_type in (OrderType.STOP, OrderType.STOP_LIMIT) else None

        try:
            confirmation = self._client.place_order(
                account_id=self._account_id,
                conid=conid,
                side=ibkr_side,
                order_type=order_type.value,
                quantity=quantity,
                limit_price=price_arg or stop_arg,
            )
        except IBKRClientError as exc:
            return self._rejected(symbol, side, order_type, quantity,
                                  limit_price, stop_price, str(exc))

        order_id = str(confirmation.get("order_id", confirmation.get("orderId", uuid.uuid4())))
        status_str = confirmation.get("order_status", confirmation.get("orderStatus", "PreSubmitted"))
        status = _STATUS_MAP.get(status_str, OrderStatus.PENDING)

        order = Order(
            order_id=order_id,
            symbol=symbol.upper(),
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            status=status,
            filled_quantity=float(confirmation.get("filled", 0) or 0),
            avg_fill_price=float(confirmation.get("avg_price", 0) or 0),
            submitted_at=datetime.utcnow().isoformat(),
            notes=str(confirmation.get("text", "")),
        )
        logger.info("IBKR paper order %s: %s %s %g → %s",
                    order_id, ibkr_side, symbol, quantity, status)
        return order

    def cancel_order(self, order_id: str) -> bool:
        try:
            result = self._client.cancel_order(self._account_id, order_id)
            return bool(result)
        except IBKRClientError as exc:
            logger.warning("IBKR cancel_order %s failed: %s", order_id, exc)
            return False

    def cancel_all_orders(self) -> int:
        orders = self.get_open_orders()
        cancelled = 0
        for o in orders:
            if self.cancel_order(o.order_id):
                cancelled += 1
        return cancelled

    def get_open_orders(self) -> list[Order]:
        raw = self._client.get_orders(force=True)
        return [
            self._parse_order(o) for o in raw
            if _STATUS_MAP.get(o.get("status", ""), OrderStatus.PENDING)
            in (OrderStatus.PENDING, OrderStatus.PARTIAL)
        ]

    def get_order(self, order_id: str) -> Order | None:
        raw = self._client.get_orders(force=False)
        for o in raw:
            oid = str(o.get("orderId", o.get("order_id", "")))
            if oid == order_id:
                return self._parse_order(o)
        return None

    def _parse_order(self, raw: dict) -> Order:
        oid      = str(raw.get("orderId", raw.get("order_id", "")))
        symbol   = str(raw.get("ticker", raw.get("symbol", ""))).upper()
        side_raw = str(raw.get("side", "BUY")).upper()
        side     = OrderSide.BUY if side_raw == "BUY" else OrderSide.SELL

        type_raw  = str(raw.get("orderType", "MKT"))
        inv_type  = {v: k for k, v in {
            "market": "MKT", "limit": "LMT",
            "stop": "STP", "stop_limit": "STPLMT",
        }.items()}
        otype = OrderType(inv_type.get(type_raw, "market"))

        status_str = str(raw.get("status", "PreSubmitted"))
        status     = _STATUS_MAP.get(status_str, OrderStatus.PENDING)

        return Order(
            order_id=oid,
            symbol=symbol,
            side=side,
            order_type=otype,
            quantity=float(raw.get("totalSize", raw.get("size", 0)) or 0),
            limit_price=float(raw.get("price", 0) or 0) or None,
            stop_price=float(raw.get("auxPrice", 0) or 0) or None,
            status=status,
            filled_quantity=float(raw.get("filledQuantity", 0) or 0),
            avg_fill_price=float(raw.get("avgPrice", 0) or 0),
            submitted_at=str(raw.get("lastExecutionTime", "")),
        )

    # ── Market data ───────────────────────────────────────────────────────────

    def get_latest_price(self, symbol: str) -> float | None:
        try:
            return self._client.get_last_price(symbol)
        except IBKRClientError as exc:
            logger.warning("IBKR get_latest_price %s failed: %s", symbol, exc)
            return None

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _rejected(
        symbol: str, side: OrderSide, order_type: OrderType,
        quantity: float, limit_price: float | None, stop_price: float | None,
        reason: str,
    ) -> Order:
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
            submitted_at=datetime.utcnow().isoformat(),
        )
