"""
Broker abstraction layer.

All brokers implement the same interface so strategies are fully
broker-agnostic. The execution engine selects the broker at runtime
based on config.

Supported
─────────
  PaperBroker   — simulated fills, no external dependency
  AlpacaBroker  — Alpaca REST API (stocks + crypto)
  IBKRBroker    — Interactive Brokers TWS/Gateway
  BinanceBroker — Binance spot / futures (crypto)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    limit_price: float | None
    stop_price: float | None
    status: OrderStatus
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    submitted_at: str = ""
    filled_at: str = ""
    notes: str = ""


@dataclass
class Position:
    symbol: str
    quantity: float
    avg_cost: float
    market_value: float
    unrealised_pnl: float
    unrealised_pnl_pct: float


@dataclass
class Account:
    broker: str
    equity: float
    cash: float
    buying_power: float
    num_positions: int
    currency: str = "USD"


class BaseBroker(ABC):
    """
    All broker implementations must satisfy this interface.
    Methods are synchronous for simplicity; wrap in asyncio.run()
    if the underlying SDK is async.
    """

    @abstractmethod
    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
    ) -> Order:
        """Submit an order and return immediately with pending status."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order. Returns True if successfully cancelled."""

    @abstractmethod
    def get_order(self, order_id: str) -> Order | None:
        """Fetch current order status."""

    @abstractmethod
    def get_open_orders(self) -> list[Order]:
        """All open (pending/partial) orders."""

    @abstractmethod
    def get_position(self, symbol: str) -> Position | None:
        """Current position for a symbol, or None if flat."""

    @abstractmethod
    def get_all_positions(self) -> list[Position]:
        """All current non-zero positions."""

    @abstractmethod
    def get_account(self) -> Account:
        """Account summary (equity, cash, buying power)."""

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float | None:
        """Best-effort latest trade price."""

    @abstractmethod
    def cancel_all_orders(self) -> int:
        """Cancel all pending orders. Returns number cancelled."""

    def is_connected(self) -> bool:
        """Liveness check. Override for brokers that maintain persistent connections."""
        try:
            self.get_account()
            return True
        except Exception:
            return False
