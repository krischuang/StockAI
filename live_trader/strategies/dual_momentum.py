"""Dual Momentum strategy (Gary Antonacci): relative + absolute momentum."""

import pandas as pd

from .base import BaseStrategy, Signal

_LOOKBACK_DAYS = 252  # ~12 months


class DualMomentumStrategy(BaseStrategy):
    """
    Step 1 — Relative momentum: pick the best performer over the lookback.
    Step 2 — Absolute momentum: hold only if that winner beats a risk-free proxy.
              If absolute momentum is negative, generate HOLD (go to cash) for all.

    Designed for a small universe of competing assets (e.g. SPY vs EFA).
    """

    def __init__(self, lookback_days: int = 252, risk_free_annual: float = 0.05):
        self.lookback_days = lookback_days
        self.risk_free_annual = risk_free_annual

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        if not data:
            return []

        # Compute lookback return for each symbol
        returns: dict[str, float] = {}
        for symbol, df in data.items():
            if len(df) < self.lookback_days:
                continue
            start_px = float(df["close"].iloc[-self.lookback_days])
            end_px = float(df["close"].iloc[-1])
            if start_px > 0:
                returns[symbol] = (end_px / start_px) - 1.0

        if not returns:
            return []

        # Remove last 1-month return (standard Jegadeesh-Titman skip)
        adjusted: dict[str, float] = {}
        for symbol, df in data.items():
            if symbol not in returns:
                continue
            skip = min(21, len(df) - 1)
            recent_start = float(df["close"].iloc[-skip])
            recent_end = float(df["close"].iloc[-1])
            skip_ret = (recent_end / recent_start) - 1.0 if recent_start > 0 else 0.0
            adjusted[symbol] = returns[symbol] - skip_ret

        if not adjusted:
            return []

        best = max(adjusted, key=lambda s: adjusted[s])
        best_ret = adjusted[best]

        # Absolute momentum threshold: risk-free proxy (daily compounded)
        rf_period = (1 + self.risk_free_annual) ** (self.lookback_days / 252) - 1

        signals: list[Signal] = []
        if best_ret > rf_period:
            strength = min(1.0, best_ret / max(rf_period * 2, 0.05))
            for symbol in data:
                if symbol == best:
                    signals.append(Signal(symbol, "buy", strength,
                                          f"Best relative momentum ({best_ret:.1%}) > risk-free"))
                else:
                    signals.append(Signal(symbol, "sell", 0.7,
                                          "Not top relative momentum asset"))
        else:
            for symbol in data:
                signals.append(Signal(symbol, "sell", 0.9,
                                      f"Absolute momentum negative ({best_ret:.1%}) — go to cash"))

        return signals
