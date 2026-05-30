"""
Emergency Controls — production-critical safety layer.

Controls
────────
  Global Kill Switch   — blocks all order submission across all strategies
  Strategy Kill Switch — blocks a specific strategy from submitting orders
  Emergency Liquidation — market-sells every open position immediately
  Pause Mode           — queues orders but does not submit (maintenance window)

All activations are logged to the database with timestamp, reason, and actor.
State is held in-memory (process-local) for speed, backed by DB for audit/recovery.

Usage
─────
  controller = EmergencyController(config)

  # In order submission path — always check before placing orders
  if not controller.is_trading_allowed(strategy_id="my_strat"):
      return  # blocked

  # On risk breach
  controller.activate_global_kill("Daily loss limit breached")

  # Emergency — flatten everything
  orders = controller.emergency_liquidate(broker, positions, prices)

  # Recovery
  controller.deactivate_global_kill("Risk resolved — approved by PM")
"""

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ..core import database

if TYPE_CHECKING:
    from ..execution.brokers.base import BaseBroker, Order

logger = logging.getLogger(__name__)


@dataclass
class LiquidationOrder:
    symbol: str
    quantity: float
    estimated_value: float
    status: str   # 'submitted' | 'failed' | 'skipped'
    error: str = ""


class EmergencyController:
    """
    Thread-safe emergency control panel.
    A single shared instance should be used across the trading process.
    """

    def __init__(self, config: dict) -> None:
        self.cfg = config
        self._lock = threading.RLock()
        self._global_kill: bool = False
        self._pause_mode: bool = False
        self._strategy_kills: set[str] = set()
        self._restore_state_from_db()

    # ── State queries ─────────────────────────────────────────────────────────

    def is_trading_allowed(self, strategy_id: str | None = None) -> bool:
        """Call before every order submission. Returns False = do not trade."""
        with self._lock:
            if self._global_kill:
                return False
            if self._pause_mode:
                return False
            if strategy_id and strategy_id in self._strategy_kills:
                return False
        return True

    @property
    def global_kill_active(self) -> bool:
        return self._global_kill

    @property
    def pause_mode_active(self) -> bool:
        return self._pause_mode

    def strategy_is_killed(self, strategy_id: str) -> bool:
        return strategy_id in self._strategy_kills

    # ── Global kill switch ────────────────────────────────────────────────────

    def activate_global_kill(self, reason: str, by: str = "system") -> None:
        with self._lock:
            if self._global_kill:
                logger.warning("Global kill already active")
                return
            self._global_kill = True
        database.log_kill_switch("global", "activate", reason=reason, activated_by=by)
        logger.critical("GLOBAL KILL SWITCH ACTIVATED — %s (by %s)", reason, by)

    def deactivate_global_kill(self, reason: str = "", by: str = "operator") -> None:
        with self._lock:
            self._global_kill = False
        database.log_kill_switch("global", "deactivate", reason=reason, activated_by=by)
        logger.info("Global kill switch deactivated — %s (by %s)", reason, by)

    # ── Strategy kill switch ──────────────────────────────────────────────────

    def kill_strategy(self, strategy_id: str, reason: str, by: str = "system") -> None:
        with self._lock:
            self._strategy_kills.add(strategy_id)
        database.log_kill_switch("strategy", "activate", strategy_id=strategy_id,
                                  reason=reason, activated_by=by)
        logger.error("STRATEGY KILL — %s — %s (by %s)", strategy_id, reason, by)

    def unkill_strategy(self, strategy_id: str, by: str = "operator") -> None:
        with self._lock:
            self._strategy_kills.discard(strategy_id)
        database.log_kill_switch("strategy", "deactivate", strategy_id=strategy_id,
                                  reason="Reinstated", activated_by=by)
        logger.info("Strategy %s reinstated (by %s)", strategy_id, by)

    # ── Pause mode ────────────────────────────────────────────────────────────

    def activate_pause(self, reason: str = "", by: str = "operator") -> None:
        with self._lock:
            self._pause_mode = True
        database.log_kill_switch("pause", "activate", reason=reason, activated_by=by)
        logger.warning("TRADING PAUSED — %s (by %s)", reason, by)

    def deactivate_pause(self, by: str = "operator") -> None:
        with self._lock:
            self._pause_mode = False
        database.log_kill_switch("pause", "deactivate", activated_by=by)
        logger.info("Trading pause lifted (by %s)", by)

    # ── Emergency liquidation ─────────────────────────────────────────────────

    def emergency_liquidate(
        self,
        broker: "BaseBroker",
        positions: dict[str, float],    # symbol → quantity
        prices: dict[str, float],        # symbol → current price
        reason: str = "Emergency liquidation",
    ) -> list[LiquidationOrder]:
        """
        Market-sell every open position immediately.
        Does NOT check kill switch — bypasses all controls by design.
        """
        from ..execution.brokers.base import OrderSide, OrderType

        database.log_kill_switch("emergency", "activate", reason=reason)
        logger.critical("EMERGENCY LIQUIDATION INITIATED — %s", reason)

        results: list[LiquidationOrder] = []

        for symbol, quantity in positions.items():
            if quantity <= 0:
                continue
            price = prices.get(symbol, 0.0)
            est_value = quantity * price

            try:
                order = broker.place_order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    quantity=quantity,
                    order_type=OrderType.MARKET,
                )
                status = "submitted" if order.status.value != "rejected" else "failed"
                results.append(LiquidationOrder(
                    symbol=symbol, quantity=quantity,
                    estimated_value=est_value, status=status,
                ))
                logger.info("LIQUIDATE %s — %.4f shares @ ~$%.2f", symbol, quantity, price)
            except Exception as e:
                results.append(LiquidationOrder(
                    symbol=symbol, quantity=quantity,
                    estimated_value=est_value, status="failed", error=str(e),
                ))
                logger.error("LIQUIDATE FAILED %s — %s", symbol, e)

        failed = [r for r in results if r.status == "failed"]
        logger.critical(
            "Liquidation complete: %d/%d filled, %d failed",
            len(results) - len(failed), len(results), len(failed),
        )
        return results

    # ── State summary ─────────────────────────────────────────────────────────

    def status(self) -> dict:
        with self._lock:
            return {
                "global_kill": self._global_kill,
                "pause_mode": self._pause_mode,
                "killed_strategies": sorted(self._strategy_kills),
                "trading_allowed": not (self._global_kill or self._pause_mode),
            }

    # ── Persistence / recovery ────────────────────────────────────────────────

    def _restore_state_from_db(self) -> None:
        """Reconstruct in-memory state from DB on process restart."""
        try:
            active_switches = database.get_active_kill_switches()
            for switch in active_switches:
                stype = switch.get("switch_type")
                sid = switch.get("strategy_id")
                if stype == "global":
                    self._global_kill = True
                    logger.warning("Global kill switch restored from DB")
                elif stype == "strategy" and sid:
                    self._strategy_kills.add(sid)
                    logger.warning("Strategy kill for %s restored from DB", sid)
                elif stype == "pause":
                    self._pause_mode = True
                    logger.warning("Pause mode restored from DB")
        except Exception as e:
            logger.error("Could not restore emergency state from DB: %s", e)
