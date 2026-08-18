"""Moving average crossover strategy."""

import pandas as pd

from .base import BaseStrategy, Signal


class MACrossoverStrategy(BaseStrategy):
    def __init__(self, short_window: int = 10, long_window: int = 30):
        self.short = short_window
        self.long = long_window

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals = []
        for symbol, df in data.items():
            if len(df) < self.long + 1:
                continue
            df = df.copy()
            df["sma_short"] = df["close"].rolling(self.short).mean()
            df["sma_long"] = df["close"].rolling(self.long).mean()
            df = df.dropna()
            if len(df) < 2:
                continue

            prev_short, prev_long = df["sma_short"].iloc[-2], df["sma_long"].iloc[-2]
            curr_short, curr_long = df["sma_short"].iloc[-1], df["sma_long"].iloc[-1]

            if prev_short <= prev_long and curr_short > curr_long:
                signals.append(Signal(symbol=symbol, action="buy", strength=0.8,
                                      reason=f"SMA{self.short} crossed above SMA{self.long}"))
            elif prev_short >= prev_long and curr_short < curr_long:
                signals.append(Signal(symbol=symbol, action="sell", strength=0.8,
                                      reason=f"SMA{self.short} crossed below SMA{self.long}"))
        return signals
