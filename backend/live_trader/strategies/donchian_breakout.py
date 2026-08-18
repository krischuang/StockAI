"""Donchian Channel Breakout strategy (Turtle Trading Rule 1)."""

import pandas as pd

from .base import BaseStrategy, Signal


class DonchianBreakoutStrategy(BaseStrategy):
    """
    Buy on N-day high breakout; sell on N-day low breakdown.
    Classic Turtle Trading rules with separate entry/exit channels.
    """

    def __init__(self, entry_period: int = 20, exit_period: int = 10):
        self.entry_period = entry_period
        self.exit_period = exit_period

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals: list[Signal] = []
        for symbol, df in data.items():
            required = self.entry_period + 1
            if len(df) < required:
                continue

            high = df["high"]
            low = df["low"]
            close = df["close"]

            upper = high.rolling(self.entry_period).max().shift(1)
            lower = low.rolling(self.exit_period).min().shift(1)

            if upper.isna().iloc[-1] or lower.isna().iloc[-1]:
                continue

            price = float(close.iloc[-1])
            prev_price = float(close.iloc[-2])
            ch_upper = float(upper.iloc[-1])
            ch_lower = float(lower.iloc[-1])
            prev_upper = float(upper.iloc[-2]) if len(upper) > 2 else ch_upper

            if price > ch_upper and prev_price <= prev_upper:
                signals.append(Signal(symbol, "buy", 0.85,
                                      f"Upper channel breakout (>{ch_upper:.2f})"))
            elif price < ch_lower:
                signals.append(Signal(symbol, "sell", 0.85,
                                      f"Below exit channel (<{ch_lower:.2f})"))

        return signals
