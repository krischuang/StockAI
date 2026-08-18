"""Trend Following strategy: long when price is above long moving average."""

import pandas as pd

from .base import BaseStrategy, Signal


class TrendFollowingStrategy(BaseStrategy):
    """
    Buy when price crosses above the slow MA and stays above the fast MA.
    Sell when price crosses below the slow MA. Uses 50/200-day defaults.
    """

    def __init__(self, fast_window: int = 50, slow_window: int = 200):
        self.fast_window = fast_window
        self.slow_window = slow_window

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals: list[Signal] = []
        for symbol, df in data.items():
            if len(df) < self.slow_window + 1:
                continue
            close = df["close"]
            fast_ma = close.rolling(self.fast_window).mean()
            slow_ma = close.rolling(self.slow_window).mean()
            if fast_ma.isna().iloc[-1] or slow_ma.isna().iloc[-1]:
                continue

            price = float(close.iloc[-1])
            fast = float(fast_ma.iloc[-1])
            slow = float(slow_ma.iloc[-1])

            prev_price = float(close.iloc[-2])
            prev_slow = float(slow_ma.iloc[-2])

            if price > slow and prev_price <= prev_slow:
                dist = (price - slow) / slow
                strength = min(1.0, 0.5 + dist * 5)
                signals.append(Signal(symbol, "buy", strength,
                                      f"Price crossed above {self.slow_window}-MA"))
            elif price < slow and prev_price >= prev_slow:
                signals.append(Signal(symbol, "sell", 0.8,
                                      f"Price crossed below {self.slow_window}-MA"))
            elif price > slow and price > fast:
                dist = (price - slow) / slow
                strength = min(1.0, 0.3 + dist * 3)
                signals.append(Signal(symbol, "buy", strength,
                                      f"Price above both {self.fast_window}/{self.slow_window}-MA"))
            elif price < slow:
                signals.append(Signal(symbol, "sell", 0.6,
                                      f"Price below {self.slow_window}-MA"))

        return signals
