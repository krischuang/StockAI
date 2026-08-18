"""Connors RSI strategy (Larry Connors): short-term mean reversion."""

import numpy as np
import pandas as pd

from .base import BaseStrategy, Signal


def _rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period,
                                    adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period,
                                       adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + gain / (loss + 1e-9)))


def _streak_rsi(close: pd.Series, streak_rsi_period: int) -> pd.Series:
    """RSI of the consecutive up/down streak length."""
    ret = close.pct_change()
    vals = ret.values
    streak = np.zeros(len(vals))
    for i in range(1, len(vals)):
        r = vals[i]
        s = streak[i - 1]
        if r > 0:
            streak[i] = s + 1 if s > 0 else 1.0
        elif r < 0:
            streak[i] = s - 1 if s < 0 else -1.0
    return _rsi(pd.Series(streak, index=close.index), streak_rsi_period)


def _pct_rank(series: pd.Series, rank_period: int) -> pd.Series:
    """Percentile rank of the most recent return over the last N returns."""
    ret = series.pct_change()
    return ret.rolling(rank_period).apply(
        lambda x: float((x[:-1] < x[-1]).sum()) / max(len(x) - 1, 1) * 100.0,
        raw=True,
    )


class ConnorsRSIStrategy(BaseStrategy):
    """
    ConnorsRSI = (RSI(3) + StreakRSI(2) + PercentileRank(100)) / 3
    Buy when CRSI < oversold (20); sell when CRSI > overbought (70).
    """

    def __init__(self, rsi3_period: int = 3, streak_period: int = 2,
                 rank_period: int = 100, oversold: float = 20.0,
                 overbought: float = 70.0):
        self.rsi3_period = rsi3_period
        self.streak_period = streak_period
        self.rank_period = rank_period
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals: list[Signal] = []
        min_len = self.rank_period + self.rsi3_period + 5
        for symbol, df in data.items():
            if len(df) < min_len:
                continue
            close = df["close"]
            rsi3 = _rsi(close, self.rsi3_period)
            s_rsi = _streak_rsi(close, self.streak_period)
            p_rank = _pct_rank(close, self.rank_period)
            crsi = (rsi3 + s_rsi + p_rank) / 3.0

            if crsi.isna().iloc[-1] or crsi.isna().iloc[-2]:
                continue

            curr = float(crsi.iloc[-1])
            prev = float(crsi.iloc[-2])

            if prev <= self.oversold and curr > self.oversold:
                strength = min(1.0, (self.oversold - prev) / self.oversold + 0.5)
                signals.append(Signal(symbol, "buy", strength,
                                      f"ConnorsRSI recovered from oversold ({prev:.1f} → {curr:.1f})"))
            elif prev >= self.overbought and curr < self.overbought:
                strength = min(1.0, (prev - self.overbought) / (100 - self.overbought) + 0.5)
                signals.append(Signal(symbol, "sell", strength,
                                      f"ConnorsRSI fell from overbought ({prev:.1f} → {curr:.1f})"))

        return signals
