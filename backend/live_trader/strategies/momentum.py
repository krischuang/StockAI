"""Momentum strategy: buy top N performers, sell bottom N performers."""

import pandas as pd

from .base import BaseStrategy, Signal


class MomentumStrategy(BaseStrategy):
    def __init__(self, lookback_days: int = 20, top_n: int = 3):
        self.lookback_days = lookback_days
        self.top_n = top_n

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        returns: dict[str, float] = {}
        for symbol, df in data.items():
            if len(df) < self.lookback_days + 1:
                continue
            df = df.tail(self.lookback_days + 1)
            ret = (df["close"].iloc[-1] / df["close"].iloc[0]) - 1
            returns[symbol] = ret

        if not returns:
            return []

        ranked = sorted(returns.items(), key=lambda x: x[1], reverse=True)
        signals = []

        for i, (symbol, ret) in enumerate(ranked):
            if i < self.top_n and ret > 0:
                strength = min(1.0, abs(ret) * 5)
                signals.append(Signal(symbol=symbol, action="buy", strength=round(strength, 2),
                                      reason=f"{self.lookback_days}d momentum: +{ret:.1%} (rank #{i+1})"))
            elif i >= len(ranked) - self.top_n and ret < 0:
                strength = min(1.0, abs(ret) * 5)
                signals.append(Signal(symbol=symbol, action="sell", strength=round(strength, 2),
                                      reason=f"{self.lookback_days}d momentum: {ret:.1%} (rank #{i+1})"))

        return signals
