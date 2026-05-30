"""
Order Management System (OMS).

Manages the full lifecycle of orders:
  submit → monitor → fill/cancel/reject

Prevents duplicate orders, tracks pending fills, and
reconciles positions with the broker after fills.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

from .brokers.base import BaseBroker, Order, OrderSide, OrderStatus, OrderType

logger = logging.getLogger(__name__)


@dataclass
class ExecutionRecord:
    order: Order
    submitted_at: str
    strategy_id: str | None = None
    signal_id: str | None = None


class OrderManager:
    def __init__(self, broker: BaseBroker, config: dict) -> None:
        self.broker = broker
        self.cfg = config.get("execution", {})
        self._active_orders: dict[str, ExecutionRecord] = {}
        self._history: list[ExecutionRecord] = []
        self._pending_symbols: set[str] = set()   # prevent duplicate orders

    # ── Submission ────────────────────────────────────────────────────────────

    def submit_buy(self, symbol: str, quantity: float, price: float | None = None,
                   strategy_id: str | None = None) -> Order | None:
        if symbol in self._pending_symbols:
            logger.warning("Skipping duplicate order for %s", symbol)
            return None

        order_type = OrderType.LIMIT if price else OrderType.MARKET
        order = self.broker.place_order(
            symbol=symbol, side=OrderSide.BUY, quantity=quantity,
            order_type=order_type, limit_price=price,
        )
        self._track(order, strategy_id)
        logger.info("BUY  %-12s  %.4f shares  status=%s", symbol, quantity, order.status)
        return order

    def submit_sell(self, symbol: str, quantity: float, price: float | None = None,
                    strategy_id: str | None = None) -> Order | None:
        if symbol in self._pending_symbols:
            logger.warning("Skipping duplicate sell for %s", symbol)
            return None

        order_type = OrderType.LIMIT if price else OrderType.MARKET
        order = self.broker.place_order(
            symbol=symbol, side=OrderSide.SELL, quantity=quantity,
            order_type=order_type, limit_price=price,
        )
        self._track(order, strategy_id)
        logger.info("SELL %-12s  %.4f shares  status=%s", symbol, quantity, order.status)
        return order

    def cancel_all(self) -> int:
        cancelled = self.broker.cancel_all_orders()
        self._pending_symbols.clear()
        logger.info("Cancelled %d orders", cancelled)
        return cancelled

    # ── Reconciliation ────────────────────────────────────────────────────────

    def reconcile(self) -> list[Order]:
        """Poll pending orders and update records. Returns newly filled orders."""
        newly_filled: list[Order] = []
        for oid, record in list(self._active_orders.items()):
            updated = self.broker.get_order(oid)
            if updated is None:
                continue
            record.order = updated
            if updated.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED):
                self._history.append(record)
                del self._active_orders[oid]
                self._pending_symbols.discard(updated.symbol)
                if updated.status == OrderStatus.FILLED:
                    newly_filled.append(updated)
                    logger.info("FILL %-12s  %.4f @ $%.4f  comm=$%.2f",
                                updated.symbol, updated.filled_quantity,
                                updated.avg_fill_price, updated.commission)
        return newly_filled

    # ── Reporting ─────────────────────────────────────────────────────────────

    def active_count(self) -> int:
        return len(self._active_orders)

    def fill_history(self) -> list[Order]:
        return [r.order for r in self._history if r.order.status == OrderStatus.FILLED]

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _track(self, order: Order, strategy_id: str | None) -> None:
        if order.status not in (OrderStatus.REJECTED,):
            self._active_orders[order.order_id] = ExecutionRecord(
                order=order,
                submitted_at=datetime.utcnow().isoformat(),
                strategy_id=strategy_id,
            )
            if order.status == OrderStatus.PENDING:
                self._pending_symbols.add(order.symbol)
        else:
            logger.warning("Order rejected: %s %s — %s",
                           order.symbol, order.side, order.notes)
