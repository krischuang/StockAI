"""
Broker Abstraction Layer.

BrokerAdapter is a thin wrapper that routes orders through:
  1. SafetyGuardrails.validate()    — hard risk limits
  2. TransactionCostEngine.compute() — attach cost breakdown to fills
  3. BaseBroker.place_order()       — actual (or simulated) execution

Three adapters ship out of the box:
  PaperBrokerAdapter    — uses PaperBroker (in-memory, no DB)
  ShadowBrokerAdapter   — uses ShadowBroker (full DB audit trail)
  LiveBrokerStubAdapter — placeholder; swap in a real broker later

ExecutionService is the single entry point for all strategies.
Strategies call ExecutionService.submit() — they never touch a broker
or the safety layer directly.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from .brokers.base import (
    Account,
    BaseBroker,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from .brokers.paper import PaperBroker
from .brokers.shadow import ShadowBroker
from .costs import CostBreakdown, CostConfig, TransactionCostEngine
from .modes import TradingMode
from .safety import OrderContext, SafetyConfig, SafetyGuardrails, SafetyResult

logger = logging.getLogger(__name__)


# ── Enriched order result ─────────────────────────────────────────────────────

@dataclass
class ExecutionResult:
    order: Order
    safety: SafetyResult
    costs: CostBreakdown | None


# ── Adapter interface ─────────────────────────────────────────────────────────

class BrokerAdapter(ABC):
    """
    Thin adapter over a BaseBroker.

    Subclasses set `mode`, provide `_broker`, and may override
    `_build_context()` to pull real account state.
    """

    mode: TradingMode

    @abstractmethod
    def _broker(self) -> BaseBroker:
        """Return the underlying broker instance."""

    def get_account(self) -> Account:
        return self._broker().get_account()

    def get_position(self, symbol: str) -> Position | None:
        return self._broker().get_position(symbol)

    def get_all_positions(self) -> list[Position]:
        return self._broker().get_all_positions()

    def get_open_orders(self) -> list[Order]:
        return self._broker().get_open_orders()

    def cancel_order(self, order_id: str) -> bool:
        return self._broker().cancel_order(order_id)

    def cancel_all_orders(self) -> int:
        return self._broker().cancel_all_orders()

    def update_prices(self, prices: dict[str, float]) -> None:
        b = self._broker()
        if hasattr(b, "update_prices"):
            b.update_prices(prices)

    def _build_context(self, strategy_id: str = "") -> OrderContext:
        account = self.get_account()
        positions = {p.symbol: p.market_value for p in self.get_all_positions()}
        return OrderContext(
            equity=account.equity,
            cash=account.cash,
            open_positions=positions,
            daily_realised_pnl=0.0,
            peak_equity=account.equity,
            trades_today=0,
            mode=self.mode,
        )


# ── Paper adapter ─────────────────────────────────────────────────────────────

class PaperBrokerAdapter(BrokerAdapter):
    mode = TradingMode.PAPER

    def __init__(
        self,
        starting_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_pct: float = 0.001,
    ) -> None:
        self._paper = PaperBroker(
            starting_capital=starting_capital,
            commission_rate=commission_rate,
            slippage_pct=slippage_pct,
        )

    def _broker(self) -> BaseBroker:
        return self._paper


# ── Shadow adapter ────────────────────────────────────────────────────────────

class ShadowBrokerAdapter(BrokerAdapter):
    mode = TradingMode.SHADOW

    def __init__(
        self,
        session_id: str,
        starting_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_pct: float = 0.001,
    ) -> None:
        self._shadow = ShadowBroker(
            session_id=session_id,
            starting_capital=starting_capital,
            commission_rate=commission_rate,
            slippage_pct=slippage_pct,
        )
        self.session_id = session_id

    def _broker(self) -> BaseBroker:
        return self._shadow


# ── Live stub adapter ─────────────────────────────────────────────────────────

class LiveBrokerStubAdapter(BrokerAdapter):
    """
    Placeholder for real-money execution.

    All order submissions are rejected with a clear message until a real
    broker (Alpaca, IBKR, etc.) is wired up. This prevents accidental
    live execution during development.
    """

    mode = TradingMode.LIVE

    def _broker(self) -> BaseBroker:
        raise NotImplementedError(
            "LiveBrokerStubAdapter: no real broker wired up. "
            "Implement a concrete LiveBroker and register it here."
        )

    def get_account(self) -> Account:
        return Account(
            broker="live_stub", equity=0.0, cash=0.0,
            buying_power=0.0, num_positions=0,
        )

    def get_position(self, symbol: str) -> Position | None:
        return None

    def get_all_positions(self) -> list[Position]:
        return []

    def get_open_orders(self) -> list[Order]:
        return []

    def cancel_order(self, order_id: str) -> bool:
        return False

    def cancel_all_orders(self) -> int:
        return 0


# ── ExecutionService ──────────────────────────────────────────────────────────

class ExecutionService:
    """
    Single entry point for order submission.

    Flow
    ────
    submit(symbol, side, qty, price)
      ├── SafetyGuardrails.validate()    → reject / pass
      ├── BrokerAdapter.place_order()    → Order
      └── TransactionCostEngine.compute() → CostBreakdown
          → ExecutionResult

    Strategies call submit() only — they never interact with the broker,
    safety layer, or cost engine directly.
    """

    def __init__(
        self,
        adapter: BrokerAdapter,
        safety_config: SafetyConfig | dict | None = None,
        cost_config: CostConfig | dict | None = None,
    ) -> None:
        self.adapter = adapter
        self.guardrails = SafetyGuardrails(safety_config)
        self.cost_engine = TransactionCostEngine(cost_config)

    def submit(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        order_type: str = "market",
        limit_price: float | None = None,
        stop_price: float | None = None,
        strategy_id: str = "",
        gross_return: float = 0.0,
        adv_shares: float = 0.0,
        holding_days: int = 1,
    ) -> ExecutionResult:
        """
        Submit an order through the full execution pipeline.

        Returns ExecutionResult — always, even when rejected by safety.
        Callers must check result.safety.approved before acting on result.order.
        """
        context = self.adapter._build_context(strategy_id)

        safety_result = self.guardrails.validate(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            context=context,
            strategy_id=strategy_id,
        )

        if not safety_result.approved:
            rejected_order = Order(
                order_id="",
                symbol=symbol,
                side=OrderSide(side),
                order_type=OrderType(order_type),
                quantity=quantity,
                limit_price=limit_price,
                stop_price=stop_price,
                status=OrderStatus.REJECTED,
                notes=safety_result.rejection_reason,
                submitted_at=datetime.utcnow().isoformat(),
            )
            return ExecutionResult(
                order=rejected_order,
                safety=safety_result,
                costs=None,
            )

        try:
            order = self.adapter._broker().place_order(
                symbol=symbol,
                side=OrderSide(side),
                quantity=quantity,
                order_type=OrderType(order_type),
                limit_price=limit_price,
                stop_price=stop_price,
            )
        except NotImplementedError as exc:
            rejected_order = Order(
                order_id="",
                symbol=symbol,
                side=OrderSide(side),
                order_type=OrderType(order_type),
                quantity=quantity,
                limit_price=limit_price,
                stop_price=stop_price,
                status=OrderStatus.REJECTED,
                notes=str(exc),
                submitted_at=datetime.utcnow().isoformat(),
            )
            return ExecutionResult(
                order=rejected_order,
                safety=safety_result,
                costs=None,
            )

        costs: CostBreakdown | None = None
        if order.status == OrderStatus.FILLED and order.avg_fill_price:
            costs = self.cost_engine.compute(
                price=order.avg_fill_price,
                quantity=order.filled_quantity,
                side=side,
                gross_return=gross_return,
                adv_shares=adv_shares,
                holding_days=holding_days,
            )

        logger.info(
            "ExecutionService [%s] %s %s %g @ %.2f → %s",
            self.adapter.mode, side.upper(), symbol, quantity, price, order.status,
        )
        return ExecutionResult(order=order, safety=safety_result, costs=costs)

    def cancel(self, order_id: str) -> bool:
        return self.adapter.cancel_order(order_id)

    def cancel_all(self) -> int:
        return self.adapter.cancel_all_orders()

    def account(self) -> Account:
        return self.adapter.get_account()

    def positions(self) -> list[Position]:
        return self.adapter.get_all_positions()

    def update_prices(self, prices: dict[str, float]) -> None:
        self.adapter.update_prices(prices)
