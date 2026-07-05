"""
Broker Abstraction Layer.

BrokerAdapter is a thin wrapper that routes orders through:
  1. SafetyGuardrails.validate()    — hard risk limits
  2. TransactionCostEngine.compute() — attach cost breakdown to fills
  3. BaseBroker.place_order()       — actual (or simulated) execution

Adapters:
  PaperBrokerAdapter        — uses PaperBroker (in-memory, no DB)
  ShadowBrokerAdapter       — uses ShadowBroker (full DB audit trail)
  IBKRPaperBrokerAdapter    — IBKR Client Portal Gateway (paper accounts only)
  LiveBrokerStubAdapter     — placeholder; swap in a real broker later

ExecutionService is the single entry point for all strategies.
Strategies call ExecutionService.submit() — they never touch a broker
or the safety layer directly.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..core import database
from ..core.timeutils import now_syd_iso, today_syd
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
from .brokers.ibkr import (
    IBKRPaperBroker,
    IBKRSecrets,
    IBKRTwsPaperBroker,
    ibkr_paper_trading_enabled,
    load_secrets,
)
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
    `build_context()` to pull real account state.

    Public interface for ExecutionService
    ──────────────────────────────────────
    Call `place_order()` — never `_broker().place_order()` directly.
    Concrete adapters may override `place_order()` to add pre-flight
    checks (e.g. account safety) before delegating to the broker.
    """

    mode: TradingMode

    @abstractmethod
    def _broker(self) -> BaseBroker:
        """Return the underlying broker instance."""

    # ── Public order interface (call this, not _broker().place_order()) ────────

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
    ) -> Order:
        """Submit an order to the underlying broker. Override to add pre-flight checks."""
        return self._broker().place_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
        )

    # ── Adapter metadata ───────────────────────────────────────────────────────

    @property
    def adapter_name(self) -> str:
        return self.__class__.__name__

    @property
    def account_id(self) -> str:
        return ""

    # ── Read-only broker methods ───────────────────────────────────────────────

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

    def get_latest_price(self, symbol: str) -> float | None:
        """Fetch the latest market price for a symbol. Returns None if unavailable."""
        b = self._broker()
        if hasattr(b, "get_latest_price"):
            return b.get_latest_price(symbol)
        return None

    def update_prices(self, prices: dict[str, float]) -> None:
        b = self._broker()
        if hasattr(b, "update_prices"):
            b.update_prices(prices)

    def build_context(self, strategy_id: str = "") -> OrderContext:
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


# ── IBKR paper adapter ───────────────────────────────────────────────────────

class IBKRPaperBrokerAdapter(BrokerAdapter):
    """
    BrokerAdapter for the IBKR paper account.

    Two transports, selected by secrets.api_mode (IBKR_API_MODE):
      "tws"    IBKRTwsPaperBroker — IB Gateway socket API (paper port 4002),
               gateway lifecycle managed by IBC in the ib-gateway container
      "cpapi"  IBKRPaperBroker    — Client Portal Gateway REST (legacy default)

    Paper accounts only — account_id must start with 'DU'. Orders additionally
    require IBKR_PAPER_TRADING_ENABLED=true (checked here AND in the broker
    AND in ibkr_paper_pipeline.submit_decision — defense in depth). The
    adapter pulls real account state from the gateway so safety guardrails
    (position size, daily loss, etc.) use live values.

    Usage
    ─────
    # Credentials from env vars, AWS Secrets Manager, or .ibkr_secrets.json:
    adapter = IBKRPaperBrokerAdapter()

    # Explicit credentials:
    adapter = IBKRPaperBrokerAdapter(
        IBKRSecrets(api_mode="tws", tws_host="ib-gateway", tws_port=4004,
                    client_id=11, account_id="DU1234567")
    )
    """

    mode = TradingMode.PAPER

    def __init__(self, secrets: IBKRSecrets | None = None) -> None:
        secrets = secrets or load_secrets()
        self._api_mode: str = getattr(secrets, "api_mode", "cpapi") or "cpapi"
        if self._api_mode == "tws":
            self._ibkr: BaseBroker = IBKRTwsPaperBroker(secrets=secrets, auto_start=True)
        else:
            self._ibkr = IBKRPaperBroker(secrets=secrets, auto_start=True)
        self._account_id: str = getattr(
            getattr(self._ibkr, "_secrets", None), "account_id", ""
        ) or ""

    def _broker(self) -> BaseBroker:
        return self._ibkr

    @property
    def account_id(self) -> str:
        return self._account_id

    @property
    def api_mode(self) -> str:
        return self._api_mode

    def close(self) -> None:
        """Stop background threads and close the connection."""
        self._ibkr.close()

    def get_latest_price(self, symbol: str) -> float | None:
        return self._ibkr.get_latest_price(symbol)

    def health(self) -> dict:
        """Gateway health (reachable, authenticated, state, trading_enabled…)."""
        if hasattr(self._ibkr, "health"):
            h = self._ibkr.health()                       # TWS broker
        else:
            h = self._ibkr._client.health()               # CP broker
            h.setdefault("api_mode", "cpapi")
            h.setdefault(
                "state",
                "CONNECTED" if h.get("authenticated")
                else ("AUTH_REQUIRED" if h.get("reachable") else "DISCONNECTED"),
            )
        h.setdefault("trading_enabled", ibkr_paper_trading_enabled())
        return h

    def tickle(self) -> dict:
        """Keep the IBKR session alive (CP transport only; no-op on TWS)."""
        if self._api_mode == "tws":
            return {"tickled": False, "detail": "not needed on the TWS transport"}
        return self._ibkr._client.tickle()

    def get_pnl(self) -> dict:
        """Daily + unrealized + realized P&L."""
        if self._api_mode == "tws":
            return {"daily_pnl": 0.0, "unrealized_pnl": 0.0, "realized_pnl": 0.0}
        return self._ibkr._client.get_account_pnl(self._account_id)

    def search_contracts(self, symbol: str, name: bool = False) -> list[dict]:
        """Search IBKR contracts by symbol (CP transport only)."""
        if self._api_mode == "tws":
            raise NotImplementedError("contract search is only available on the cpapi transport")
        return self._ibkr._client.search_contracts(symbol, name=name)

    def place_order_raw(self, orders: list[dict]) -> Any:
        """
        Raw paper order placement for the dev-mode test panel (CP only).

        Bypasses ExecutionService and SafetyGuardrails — for testing only.
        Still requires IBKR_PAPER_TRADING_ENABLED=true.
        """
        if not ibkr_paper_trading_enabled():
            raise PermissionError(
                "IBKR order submission disabled — set IBKR_PAPER_TRADING_ENABLED=true to enable"
            )
        if self._api_mode == "tws":
            raise NotImplementedError("raw order placement is only available on the cpapi transport")
        account_id = self._ibkr._account_id
        filled = [{**o, "acctId": account_id} for o in orders]
        return self._ibkr._client.place_order_raw(account_id, filled)

    def confirm_order_reply(self, reply_id: str) -> Any:
        """Send confirmed=true to an IBKR order confirmation prompt (CP only)."""
        if self._api_mode == "tws":
            raise NotImplementedError("order replies are only used on the cpapi transport")
        return self._ibkr._client.confirm_order_reply(reply_id)

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
    ) -> Order:
        """Verify paper account + master switch before forwarding to IBKR."""
        if not ibkr_paper_trading_enabled():
            reason = (
                "IBKR order submission disabled — set IBKR_PAPER_TRADING_ENABLED=true "
                "to allow paper orders"
            )
            logger.warning("IBKR order blocked: %s", reason)
            return Order(
                order_id="", symbol=symbol, side=side, order_type=order_type,
                quantity=quantity, limit_price=None, stop_price=None,
                status=OrderStatus.REJECTED, notes=reason,
                submitted_at=now_syd_iso(),
            )
        account_id = getattr(self, "_account_id", "") or ""
        if not account_id.upper().startswith("DU"):
            reason = (
                f"ACCOUNT SAFETY: order blocked — '{account_id}' is not a paper account "
                f"(must start with 'DU'). Do not use live accounts here."
            )
            logger.critical(reason)
            try:
                database.save_safety_violation({
                    "symbol": symbol, "side": side.value, "quantity": quantity,
                    "price": 0.0, "order_value": 0.0, "strategy_id": "",
                    "mode": self.mode.value, "violations": [reason],
                    "rejected_at": now_syd_iso(),
                })
            except Exception:
                pass
            return Order(
                order_id="", symbol=symbol, side=side, order_type=order_type,
                quantity=quantity, limit_price=None, stop_price=None,
                status=OrderStatus.REJECTED, notes=reason,
                submitted_at=now_syd_iso(),
            )
        return self._ibkr.place_order(
            symbol=symbol, side=side, quantity=quantity,
            order_type=order_type, limit_price=limit_price, stop_price=stop_price,
        )

    def build_context(self, strategy_id: str = "") -> "OrderContext":
        """Pull live account state from the IBKR gateway for safety checks.

        daily_realised_pnl/trades_today/traded_notional_today were previously
        hardcoded to 0 here (and still are in the other adapters below) —
        which silently disabled the "max trades/day" and "daily loss" safety
        checks in SafetyGuardrails.validate() for every order, since those
        checks compare against fields that never moved. Computed for real
        here since this is the adapter the live autonomous IBKR paper
        pipeline actually uses.
        """
        try:
            account = self._ibkr.get_account()
            positions = {p.symbol: p.market_value for p in self._ibkr.get_all_positions()}
        except Exception:
            account = Account(broker="ibkr_paper", equity=0, cash=0,
                              buying_power=0, num_positions=0)
            positions = {}

        today = today_syd().isoformat()
        trades_today = 0
        traded_notional_today = 0.0
        daily_realised_pnl = 0.0
        try:
            decisions_by_id = {
                d["id"]: d for d in database.get_ibkr_paper_decisions(limit=2000)
            }
            for order in database.get_ibkr_paper_orders(status="filled", limit=2000):
                if not order.get("submitted_at", "").startswith(today):
                    continue
                dec = decisions_by_id.get(order.get("decision_id"))
                if not dec:
                    continue
                qty = float(dec.get("quantity", 0) or 0)
                price = float(dec.get("estimated_price", 0) or 0)
                trades_today += 1
                traded_notional_today += abs(qty * price)

            snapshots_today = [
                s for s in database.get_ibkr_account_snapshots(limit=200)
                if s.get("snapshot_at", "").startswith(today)
            ]
            if snapshots_today:
                start_of_day_equity = float(snapshots_today[-1].get("equity", 0) or 0)
                if start_of_day_equity > 0:
                    daily_realised_pnl = account.equity - start_of_day_equity
        except Exception as exc:
            logger.warning("IBKRPaperBrokerAdapter.build_context: daily stats unavailable: %s", exc)

        return OrderContext(
            equity=account.equity,
            cash=account.cash,
            open_positions=positions,
            daily_realised_pnl=daily_realised_pnl,
            peak_equity=account.equity,
            trades_today=trades_today,
            mode=self.mode,
            traded_notional_today=traded_notional_today,
        )


# ── IBKR shadow adapter ──────────────────────────────────────────────────────

class IBKRShadowBrokerAdapter(BrokerAdapter):
    """
    BrokerAdapter for shadow (virtual) mode alongside IBKR paper/live setup.

    Order execution is handled by ShadowBroker — a fully virtual broker that
    simulates fills, tracks positions, and persists all events to the database.
    No order placement API call is ever sent to IBKR from this adapter.

    Market data (price quotes for fill simulation) must be injected via
    update_prices() from an external price feed — IBKR is NOT contacted
    for pricing from within this adapter.

    Shadow mode provides a complete audit trail (shadow_orders, shadow_fills,
    shadow_positions tables) without touching any real brokerage account.
    """

    mode = TradingMode.SHADOW

    def __init__(
        self,
        session_id: str = "ibkr_shadow",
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
        return self._shadow  # always ShadowBroker — never any IBKR broker

    def close(self) -> None:
        pass  # ShadowBroker has no background threads

    def build_context(self, strategy_id: str = "") -> "OrderContext":
        account = self._shadow.get_account()
        positions = {p.symbol: p.market_value for p in self._shadow.get_all_positions()}
        return OrderContext(
            equity=account.equity,
            cash=account.cash,
            open_positions=positions,
            daily_realised_pnl=0.0,
            peak_equity=account.equity,
            trades_today=0,
            mode=self.mode,
        )


# ── IBKR live adapter (placeholder) ─────────────────────────────────────────

class IBKRLiveBrokerAdapter(BrokerAdapter):
    """
    Placeholder for IBKR real-money (live-account) trading.

    All order submissions are rejected with a clear message until a concrete
    live-account IBKRBroker is implemented and wired up here.  This prevents
    accidental live execution during development.
    """

    mode = TradingMode.LIVE

    def _broker(self) -> BaseBroker:
        raise NotImplementedError(
            "IBKRLiveBrokerAdapter: live-account trading is not yet implemented. "
            "Implement a concrete IBKRLiveBroker (non-DU account) and register it here."
        )

    def get_account(self) -> Account:
        return Account(broker="ibkr_live", equity=0.0, cash=0.0,
                       buying_power=0.0, num_positions=0)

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

        Every attempt is persisted to the execution_audit table regardless
        of outcome, so the full order history is always auditable.
        """
        request_id = str(uuid.uuid4())
        context = self.adapter.build_context(strategy_id)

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
                submitted_at=now_syd_iso(),
            )
            self._save_audit(
                request_id, strategy_id, rejected_order, safety_result,
                submitted_to_broker=False,
                price_estimate=price, limit_price=limit_price, stop_price=stop_price,
                latency_ms=0,
                error_type="safety_rejection",
                error_message=safety_result.rejection_reason or "",
            )
            return ExecutionResult(order=rejected_order, safety=safety_result, costs=None)

        t0 = time.monotonic()
        try:
            order = self.adapter.place_order(
                symbol=symbol,
                side=OrderSide(side),
                quantity=quantity,
                order_type=OrderType(order_type),
                limit_price=limit_price,
                stop_price=stop_price,
            )
        except NotImplementedError as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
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
                submitted_at=now_syd_iso(),
            )
            self._save_audit(
                request_id, strategy_id, rejected_order, safety_result,
                submitted_to_broker=False,
                price_estimate=price, limit_price=limit_price, stop_price=stop_price,
                latency_ms=latency_ms,
                error_type="not_implemented",
                error_message=str(exc),
            )
            return ExecutionResult(order=rejected_order, safety=safety_result, costs=None)

        latency_ms = int((time.monotonic() - t0) * 1000)
        submitted = order.status != OrderStatus.REJECTED

        costs: CostBreakdown | None = None
        cost_json = ""
        if order.status == OrderStatus.FILLED and order.avg_fill_price:
            costs = self.cost_engine.compute(
                price=order.avg_fill_price,
                quantity=order.filled_quantity,
                side=side,
                gross_return=gross_return,
                adv_shares=adv_shares,
                holding_days=holding_days,
            )
            if costs:
                cost_json = json.dumps({
                    "total_cost": costs.total_cost,
                    "commission": costs.commission,
                    "slippage_cost": costs.slippage_cost,
                    "market_impact_cost": costs.market_impact_cost,
                    "net_return": costs.net_return,
                })

        self._save_audit(
            request_id, strategy_id, order, safety_result,
            submitted_to_broker=submitted,
            price_estimate=price, limit_price=limit_price, stop_price=stop_price,
            latency_ms=latency_ms,
            cost_breakdown=cost_json,
            error_type="broker_rejection" if order.status == OrderStatus.REJECTED else "",
            error_message=order.notes or "" if order.status == OrderStatus.REJECTED else "",
        )

        logger.info(
            "ExecutionService [%s] %s %s %g @ %.2f → %s (%dms)",
            self.adapter.mode, side.upper(), symbol, quantity, price,
            order.status, latency_ms,
        )
        return ExecutionResult(order=order, safety=safety_result, costs=costs)

    def _save_audit(
        self,
        request_id: str,
        strategy_id: str,
        order: Order,
        safety: SafetyResult,
        submitted_to_broker: bool,
        price_estimate: float = 0.0,
        limit_price: float | None = None,
        stop_price: float | None = None,
        cost_breakdown: str = "",
        latency_ms: int = 0,
        error_type: str = "",
        error_message: str = "",
        broker_response_raw: str = "",
    ) -> None:
        try:
            database.save_execution_audit({
                "request_id": request_id,
                "strategy_id": strategy_id,
                "trading_mode": self.adapter.mode.value,
                "broker_adapter": self.adapter.adapter_name,
                "account_id": self.adapter.account_id,
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.quantity,
                "order_type": order.order_type.value,
                "safety_approved": safety.approved,
                "rejection_reason": safety.rejection_reason or (order.notes or ""),
                "submitted_to_broker": submitted_to_broker,
                "broker_order_id": order.order_id or "",
                "price_estimate": price_estimate,
                "limit_price": limit_price,
                "stop_price": stop_price,
                "cost_breakdown": cost_breakdown,
                "latency_ms": latency_ms,
                "error_type": error_type,
                "error_message": error_message,
                "broker_response_raw": broker_response_raw,
                "filled_quantity": order.filled_quantity,
                "avg_fill_price": order.avg_fill_price,
                "commission": order.commission,
            })
        except Exception as exc:
            logger.warning("Execution audit logging failed: %s", exc)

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
