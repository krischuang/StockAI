"""
Shadow Broker.

Behaves identically to PaperBroker — virtual fills, no real orders — but
persists every event (order, fill, position snapshot) to the platform
database so the shadow session can be audited and compared against live.

Shadow mode is the final validation stage before real capital is deployed.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from ...core import database
from .base import Account, BaseBroker, Order, OrderSide, OrderStatus, OrderType, Position


class ShadowBroker(BaseBroker):
    """
    Virtual broker that mirrors live behaviour without sending real orders.

    All events are persisted to shadow_orders / shadow_fills / shadow_positions
    tables keyed by session_id.
    """

    def __init__(
        self,
        session_id: str,
        starting_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_pct: float = 0.001,
    ) -> None:
        self.session_id = session_id
        self.cash = starting_capital
        self.starting_capital = starting_capital
        self.commission_rate = commission_rate
        self.slippage_pct = slippage_pct
        self._positions: dict[str, dict] = {}
        self._orders: dict[str, Order] = {}
        self._prices: dict[str, float] = {}
        self._trades_today: int = 0
        self._daily_pnl: float = 0.0

    # ── Price feed ─────────────────────────────────────────────────────────────

    def update_prices(self, prices: dict[str, float]) -> None:
        self._prices.update(prices)

    # ── Core order lifecycle ───────────────────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
    ) -> Order:
        oid = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        price = self._prices.get(symbol, 0.0)

        if price <= 0:
            order = Order(
                order_id=oid, symbol=symbol, side=side,
                order_type=order_type, quantity=quantity,
                limit_price=limit_price, stop_price=stop_price,
                status=OrderStatus.REJECTED, notes="No price available",
                submitted_at=now,
            )
            self._orders[oid] = order
            database.save_shadow_order(self.session_id, _order_to_dict(order))
            return order

        exec_price = (
            price * (1 + self.slippage_pct)
            if side == OrderSide.BUY
            else price * (1 - self.slippage_pct)
        )
        comm = exec_price * quantity * self.commission_rate
        realised_pnl: float = 0.0

        if side == OrderSide.BUY:
            total_cost = exec_price * quantity + comm
            if total_cost > self.cash:
                order = Order(
                    order_id=oid, symbol=symbol, side=side,
                    order_type=order_type, quantity=quantity,
                    limit_price=limit_price, stop_price=stop_price,
                    status=OrderStatus.REJECTED,
                    notes=f"Insufficient cash: need {total_cost:.2f}, have {self.cash:.2f}",
                    submitted_at=now,
                )
                self._orders[oid] = order
                database.save_shadow_order(self.session_id, _order_to_dict(order))
                return order

            self.cash -= total_cost
            pos = self._positions.get(symbol, {"qty": 0.0, "avg_cost": 0.0})
            new_qty = pos["qty"] + quantity
            pos["avg_cost"] = (pos["qty"] * pos["avg_cost"] + quantity * exec_price) / new_qty
            pos["qty"] = new_qty
            self._positions[symbol] = pos

        else:  # SELL
            pos = self._positions.get(symbol, {"qty": 0.0, "avg_cost": 0.0})
            sell_qty = min(quantity, pos["qty"])
            if sell_qty <= 0:
                order = Order(
                    order_id=oid, symbol=symbol, side=side,
                    order_type=order_type, quantity=quantity,
                    limit_price=limit_price, stop_price=stop_price,
                    status=OrderStatus.REJECTED, notes="No position to sell",
                    submitted_at=now,
                )
                self._orders[oid] = order
                database.save_shadow_order(self.session_id, _order_to_dict(order))
                return order

            quantity = sell_qty
            proceeds = exec_price * quantity - comm
            realised_pnl = (exec_price - pos["avg_cost"]) * quantity - comm
            self._daily_pnl += realised_pnl
            self.cash += proceeds
            pos["qty"] -= quantity
            if pos["qty"] < 1e-6:
                del self._positions[symbol]
            else:
                self._positions[symbol] = pos

        order = Order(
            order_id=oid, symbol=symbol, side=side,
            order_type=order_type, quantity=quantity,
            limit_price=limit_price, stop_price=stop_price,
            status=OrderStatus.FILLED,
            filled_quantity=quantity, avg_fill_price=exec_price,
            commission=comm, submitted_at=now, filled_at=now,
        )
        self._orders[oid] = order
        self._trades_today += 1

        database.save_shadow_order(self.session_id, _order_to_dict(order))
        database.save_shadow_fill(self.session_id, {
            "order_id": oid, "symbol": symbol,
            "side": side.value, "quantity": quantity,
            "fill_price": exec_price, "commission": comm,
            "realised_pnl": realised_pnl, "filled_at": now,
        })
        self._persist_positions()
        return order

    def cancel_order(self, order_id: str) -> bool:
        order = self._orders.get(order_id)
        if order and order.status == OrderStatus.PENDING:
            order.status = OrderStatus.CANCELLED
            database.save_shadow_order(self.session_id, _order_to_dict(order))
            return True
        return False

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def get_open_orders(self) -> list[Order]:
        return [o for o in self._orders.values() if o.status == OrderStatus.PENDING]

    def get_position(self, symbol: str) -> Position | None:
        pos = self._positions.get(symbol)
        if not pos or pos["qty"] < 1e-6:
            return None
        price = self._prices.get(symbol, pos["avg_cost"])
        mkt_value = price * pos["qty"]
        pnl = mkt_value - pos["avg_cost"] * pos["qty"]
        return Position(
            symbol=symbol, quantity=pos["qty"], avg_cost=pos["avg_cost"],
            market_value=mkt_value, unrealised_pnl=pnl,
            unrealised_pnl_pct=pnl / (pos["avg_cost"] * pos["qty"] + 1e-9),
        )

    def get_all_positions(self) -> list[Position]:
        return [p for sym in list(self._positions)
                if (p := self.get_position(sym)) is not None]

    def get_account(self) -> Account:
        mkt_value = sum(
            self._prices.get(sym, pos["avg_cost"]) * pos["qty"]
            for sym, pos in self._positions.items()
        )
        equity = self.cash + mkt_value
        return Account(
            broker="shadow", equity=equity, cash=self.cash,
            buying_power=self.cash, num_positions=len(self._positions),
        )

    def get_latest_price(self, symbol: str) -> float | None:
        return self._prices.get(symbol)

    def cancel_all_orders(self) -> int:
        count = 0
        for order in self._orders.values():
            if order.status == OrderStatus.PENDING:
                order.status = OrderStatus.CANCELLED
                count += 1
        return count

    # ── PnL snapshot ───────────────────────────────────────────────────────────

    def record_pnl_snapshot(self, date: str) -> None:
        """Call once per day to persist an equity/PnL snapshot."""
        account = self.get_account()
        unrealised = sum(
            (self._prices.get(sym, pos["avg_cost"]) - pos["avg_cost"]) * pos["qty"]
            for sym, pos in self._positions.items()
        )
        database.save_shadow_pnl_snapshot(self.session_id, {
            "date": date,
            "equity": account.equity,
            "cash": self.cash,
            "num_positions": account.num_positions,
            "realised_pnl": self._daily_pnl,
            "unrealised_pnl": unrealised,
            "total_pnl": self._daily_pnl + unrealised,
            "trades_today": self._trades_today,
        })
        self._daily_pnl = 0.0
        self._trades_today = 0

    def reset_daily_counters(self) -> None:
        self._daily_pnl = 0.0
        self._trades_today = 0

    # ── Internal ───────────────────────────────────────────────────────────────

    def _persist_positions(self) -> None:
        rows = [
            {
                "symbol": sym,
                "quantity": pos["qty"],
                "avg_cost": pos["avg_cost"],
                "market_value": self._prices.get(sym, pos["avg_cost"]) * pos["qty"],
                "unrealised_pnl": (
                    (self._prices.get(sym, pos["avg_cost"]) - pos["avg_cost"]) * pos["qty"]
                ),
            }
            for sym, pos in self._positions.items()
        ]
        database.upsert_shadow_positions(self.session_id, rows)


def _order_to_dict(order: Order) -> dict:
    return {
        "order_id": order.order_id,
        "symbol": order.symbol,
        "side": order.side.value,
        "order_type": order.order_type.value,
        "quantity": order.quantity,
        "limit_price": order.limit_price,
        "stop_price": order.stop_price,
        "status": order.status.value,
        "filled_quantity": order.filled_quantity,
        "avg_fill_price": order.avg_fill_price,
        "commission": order.commission,
        "submitted_at": order.submitted_at,
        "filled_at": order.filled_at,
        "notes": order.notes,
    }
