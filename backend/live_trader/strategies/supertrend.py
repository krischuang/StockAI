"""SuperTrend strategy: ATR-based trend filter."""

import numpy as np
import pandas as pd

from .base import BaseStrategy, Signal


def _compute_supertrend(df: pd.DataFrame, period: int, multiplier: float
                        ) -> tuple[np.ndarray, np.ndarray]:
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(close)

    # ATR via Wilder smoothing
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i - 1]),
                    abs(low[i] - close[i - 1]))
    alpha = 1.0 / period
    atr = np.empty(n)
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

    hl2 = (high + low) / 2.0
    basic_up = hl2 + multiplier * atr
    basic_lo = hl2 - multiplier * atr

    final_up = basic_up.copy()
    final_lo = basic_lo.copy()
    st = np.full(n, np.nan)
    direction = np.ones(n)  # 1 = bullish, -1 = bearish

    for i in range(1, n):
        final_up[i] = (basic_up[i]
                       if (basic_up[i] < final_up[i - 1] or close[i - 1] > final_up[i - 1])
                       else final_up[i - 1])
        final_lo[i] = (basic_lo[i]
                       if (basic_lo[i] > final_lo[i - 1] or close[i - 1] < final_lo[i - 1])
                       else final_lo[i - 1])

        if np.isnan(st[i - 1]):
            direction[i] = 1.0
        elif st[i - 1] == final_up[i - 1]:
            direction[i] = -1.0 if close[i] <= final_up[i] else 1.0
        else:
            direction[i] = 1.0 if close[i] >= final_lo[i] else -1.0

        st[i] = final_lo[i] if direction[i] == 1.0 else final_up[i]

    return st, direction


class SuperTrendStrategy(BaseStrategy):
    """
    Buy when price crosses above the SuperTrend line.
    Sell when price crosses below it.
    """

    def __init__(self, atr_period: int = 10, multiplier: float = 3.0):
        self.atr_period = atr_period
        self.multiplier = multiplier

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals: list[Signal] = []
        for symbol, df in data.items():
            if len(df) < self.atr_period + 2:
                continue

            st, direction = _compute_supertrend(df, self.atr_period, self.multiplier)

            curr_dir = direction[-1]
            prev_dir = direction[-2]

            if np.isnan(st[-1]) or np.isnan(st[-2]):
                continue

            if curr_dir == 1.0 and prev_dir == -1.0:
                signals.append(Signal(symbol, "buy", 0.9,
                                      "Price crossed above SuperTrend (bullish flip)"))
            elif curr_dir == -1.0 and prev_dir == 1.0:
                signals.append(Signal(symbol, "sell", 0.9,
                                      "Price crossed below SuperTrend (bearish flip)"))
            elif curr_dir == 1.0:
                signals.append(Signal(symbol, "buy", 0.5,
                                      "Price above SuperTrend (bullish trend)"))
            else:
                signals.append(Signal(symbol, "sell", 0.5,
                                      "Price below SuperTrend (bearish trend)"))

        return signals
