"""RSI mean-reversion strategy: buy oversold, sell overbought."""

import numpy as np
import pandas as pd

from .base import BaseStrategy, Signal


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


class RSIMeanReversionStrategy(BaseStrategy):
    def __init__(self, rsi_period: int = 14, oversold: float = 30, overbought: float = 70, lookback_days: int = 60):
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.lookback_days = lookback_days

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals = []
        for symbol, df in data.items():
            if len(df) < self.rsi_period + 2:
                continue
            df = df.tail(self.lookback_days).copy()
            df["rsi"] = _rsi(df["close"], self.rsi_period)
            df = df.dropna(subset=["rsi"])
            if len(df) < 2:
                continue

            prev_rsi = df["rsi"].iloc[-2]
            curr_rsi = df["rsi"].iloc[-1]

            if prev_rsi <= self.oversold and curr_rsi > self.oversold:
                # RSI recovering from oversold — buy signal
                strength = min(1.0, (self.oversold - prev_rsi + 5) / 20)
                signals.append(Signal(symbol=symbol, action="buy", strength=round(strength, 2),
                                      reason=f"RSI recovering from oversold ({prev_rsi:.1f} → {curr_rsi:.1f})"))
            elif prev_rsi >= self.overbought and curr_rsi < self.overbought:
                # RSI dropping from overbought — sell signal
                strength = min(1.0, (prev_rsi - self.overbought + 5) / 20)
                signals.append(Signal(symbol=symbol, action="sell", strength=round(strength, 2),
                                      reason=f"RSI dropping from overbought ({prev_rsi:.1f} → {curr_rsi:.1f})"))
        return signals
