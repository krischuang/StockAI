"""
Position sizing engine.

Translates signals + portfolio state into target position sizes.
Uses the configured portfolio construction method for sizing, with
signal confidence as an additional scaling factor.
"""

from dataclasses import dataclass

import numpy as np

from .brokers.base import Account


@dataclass
class SizingOrder:
    symbol: str
    target_quantity: float
    target_value: float
    direction: str          # 'buy' | 'sell' | 'hold'
    reason: str


class PositionSizer:
    def __init__(self, config: dict) -> None:
        self.cfg = config.get("execution", {})
        self.max_pos_pct = self.cfg.get("max_position_pct", 0.20)
        self.min_order_value = self.cfg.get("min_order_value", 100.0)

    def size(
        self,
        signals: list[dict],           # [{symbol, action, strength, confidence, expected_return}]
        current_positions: dict[str, float],  # symbol → current market value
        account: Account,
        prices: dict[str, float],
    ) -> list[SizingOrder]:
        orders: list[SizingOrder] = []
        portfolio_equity = account.equity

        for sig in signals:
            sym = sig["symbol"]
            action = sig["action"]
            confidence = sig.get("confidence", 0.5)
            strength = sig.get("strength", 0.5)

            if action == "hold":
                continue

            price = prices.get(sym, 0.0)
            if price <= 0:
                continue

            current_value = current_positions.get(sym, 0.0)
            current_qty = current_value / price if price > 0 else 0.0

            if action == "buy":
                # Scale target allocation by signal confidence × strength
                target_alloc = self.max_pos_pct * confidence * strength
                target_value = portfolio_equity * target_alloc
                target_qty = target_value / price

                delta_qty = target_qty - current_qty
                delta_value = delta_qty * price

                if abs(delta_value) < self.min_order_value:
                    continue

                direction = "buy" if delta_qty > 0 else "sell"
                orders.append(SizingOrder(
                    symbol=sym, target_quantity=abs(delta_qty),
                    target_value=abs(delta_value),
                    direction=direction,
                    reason=sig.get("reason", "signal"),
                ))

            elif action == "sell" and current_qty > 0:
                orders.append(SizingOrder(
                    symbol=sym, target_quantity=current_qty,
                    target_value=current_value,
                    direction="sell",
                    reason=sig.get("reason", "signal"),
                ))

        return orders
