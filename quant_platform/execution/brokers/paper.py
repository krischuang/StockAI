"""Paper broker — simulated fills for research and paper trading."""

import uuid
from datetime import datetime

from .base import (Account, BaseBroker, Order, OrderSide, OrderStatus,
                   OrderType, Position)


class PaperBroker(BaseBroker):
    """
    Simulates a broker in memory. No external connections.
    Fills market orders immediately at the provided price (or last known price).
    """

    def __init__(
        self,
        starting_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_pct: float = 0.001,
    ) -> None:
        self.cash = starting_capital
        self.starting_capital = starting_capital
        self.commission_rate = commission_rate
        self.slippage_pct = slippage_pct
        self._positions: dict[str, dict] = {}    # symbol → {qty, avg_cost}
        self._orders: dict[str, Order] = {}
        self._prices: dict[str, float] = {}      # symbol → last price

    def update_prices(self, prices: dict[str, float]) -> None:
        self._prices.update(prices)

    def place_order(self, symbol: str, side: OrderSide, quantity: float,
                    order_type: OrderType = OrderType.MARKET,
                    limit_price: float | None = None,
                    stop_price: float | None = None) -> Order:
        oid = str(uuid.uuid4())
        price = self._prices.get(symbol, 0.0)
        if price <= 0:
            order = Order(
                order_id=oid, symbol=symbol, side=side,
                order_type=order_type, quantity=quantity,
                limit_price=limit_price, stop_price=stop_price,
                status=OrderStatus.REJECTED, notes="No price available",
                submitted_at=datetime.utcnow().isoformat(),
            )
            self._orders[oid] = order
            return order

        # Apply slippage
        exec_price = price * (1 + self.slippage_pct) if side == OrderSide.BUY \
            else price * (1 - self.slippage_pct)
        comm = exec_price * quantity * self.commission_rate

        if side == OrderSide.BUY:
            total_cost = exec_price * quantity + comm
            if total_cost > self.cash:
                order = Order(
                    order_id=oid, symbol=symbol, side=side,
                    order_type=order_type, quantity=quantity,
                    limit_price=limit_price, stop_price=stop_price,
                    status=OrderStatus.REJECTED,
                    notes=f"Insufficient cash: need {total_cost:.2f}, have {self.cash:.2f}",
                    submitted_at=datetime.utcnow().isoformat(),
                )
                self._orders[oid] = order
                return order
            self.cash -= total_cost
            pos = self._positions.get(symbol, {"qty": 0.0, "avg_cost": 0.0})
            new_qty = pos["qty"] + quantity
            pos["avg_cost"] = (pos["qty"] * pos["avg_cost"] + quantity * exec_price) / new_qty
            pos["qty"] = new_qty
            self._positions[symbol] = pos

        else:  # SELL
            pos = self._positions.get(symbol, {"qty": 0.0, "avg_cost": 0.0})
            if pos["qty"] < quantity:
                quantity = pos["qty"]  # sell whatever we have
            if quantity <= 0:
                order = Order(
                    order_id=oid, symbol=symbol, side=side,
                    order_type=order_type, quantity=quantity,
                    limit_price=limit_price, stop_price=stop_price,
                    status=OrderStatus.REJECTED, notes="No position to sell",
                    submitted_at=datetime.utcnow().isoformat(),
                )
                self._orders[oid] = order
                return order
            proceeds = exec_price * quantity - comm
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
            commission=comm,
            submitted_at=datetime.utcnow().isoformat(),
            filled_at=datetime.utcnow().isoformat(),
        )
        self._orders[oid] = order
        return order

    def cancel_order(self, order_id: str) -> bool:
        order = self._orders.get(order_id)
        if order and order.status == OrderStatus.PENDING:
            order.status = OrderStatus.CANCELLED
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
        return [p for sym in self._positions
                if (p := self.get_position(sym)) is not None]

    def get_account(self) -> Account:
        mkt_value = sum(
            self._prices.get(sym, pos["avg_cost"]) * pos["qty"]
            for sym, pos in self._positions.items()
        )
        equity = self.cash + mkt_value
        return Account(
            broker="paper", equity=equity, cash=self.cash,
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
