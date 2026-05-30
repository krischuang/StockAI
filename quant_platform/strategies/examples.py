"""
Example strategies demonstrating the BaseStrategy interface.
These replicate the logic from live_trader/strategies/ but conform
to the new BaseStrategy contract with parameter spaces for optimisation.
"""

import numpy as np
import pandas as pd

from .base import BaseStrategy, ParameterSpace, Signal


class MACrossoverStrategy(BaseStrategy):
    name = "ma_crossover"

    def __init__(self, short_window: int = 10, long_window: int = 30, **_) -> None:
        super().__init__(short_window=short_window, long_window=long_window)
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals: list[Signal] = []
        for sym, df in data.items():
            if len(df) < self.long_window + 2:
                continue
            close = df["close"]
            short_ma = close.rolling(self.short_window).mean()
            long_ma = close.rolling(self.long_window).mean()

            prev_cross = short_ma.iloc[-2] - long_ma.iloc[-2]
            curr_cross = short_ma.iloc[-1] - long_ma.iloc[-1]

            if prev_cross < 0 and curr_cross > 0:
                strength = min(abs(curr_cross) / (long_ma.iloc[-1] + 1e-9) * 10, 1.0)
                signals.append(Signal(sym, "buy", strength=strength,
                                      confidence=0.6, expected_return=0.05,
                                      reason=f"MA({self.short_window}) crossed above MA({self.long_window})"))
            elif prev_cross > 0 and curr_cross < 0:
                signals.append(Signal(sym, "sell", strength=0.8,
                                      confidence=0.6, expected_return=-0.03,
                                      reason=f"MA({self.short_window}) crossed below MA({self.long_window})"))
        return signals

    def get_parameter_space(self) -> ParameterSpace:
        return (ParameterSpace()
                .add_int("short_window", 5, 20)
                .add_int("long_window", 20, 60))


class RSIMeanReversionStrategy(BaseStrategy):
    name = "rsi_mean_reversion"

    def __init__(self, rsi_period: int = 14, oversold: float = 30,
                 overbought: float = 70, lookback_days: int = 60, **_) -> None:
        super().__init__(rsi_period=rsi_period, oversold=oversold,
                         overbought=overbought, lookback_days=lookback_days)
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.lookback_days = lookback_days

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        signals: list[Signal] = []
        for sym, df in data.items():
            if len(df) < self.rsi_period + 5:
                continue
            close = df["close"].iloc[-self.lookback_days:]
            rsi = self._rsi(close, self.rsi_period)
            if rsi.isna().iloc[-1]:
                continue
            current_rsi = float(rsi.iloc[-1])
            prev_rsi = float(rsi.iloc[-2])

            if prev_rsi <= self.oversold and current_rsi > self.oversold:
                strength = (self.oversold - min(prev_rsi, self.oversold)) / self.oversold
                signals.append(Signal(sym, "buy", strength=min(strength, 1.0),
                                      confidence=0.65, expected_return=0.06,
                                      reason=f"RSI({self.rsi_period}) reverting from oversold {current_rsi:.1f}"))
            elif prev_rsi >= self.overbought and current_rsi < self.overbought:
                signals.append(Signal(sym, "sell", strength=0.7,
                                      confidence=0.65, expected_return=-0.04,
                                      reason=f"RSI({self.rsi_period}) reverting from overbought {current_rsi:.1f}"))
        return signals

    def get_parameter_space(self) -> ParameterSpace:
        return (ParameterSpace()
                .add_int("rsi_period", 7, 21)
                .add_float("oversold", 20.0, 35.0)
                .add_float("overbought", 65.0, 80.0))

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))


class MomentumStrategy(BaseStrategy):
    name = "momentum"

    def __init__(self, lookback_days: int = 20, top_n: int = 3, **_) -> None:
        super().__init__(lookback_days=lookback_days, top_n=top_n)
        self.lookback_days = lookback_days
        self.top_n = top_n

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        momentum: dict[str, float] = {}
        for sym, df in data.items():
            if len(df) < self.lookback_days + 1:
                continue
            close = df["close"]
            ret = (close.iloc[-1] / close.iloc[-self.lookback_days]) - 1
            momentum[sym] = float(ret)

        if not momentum:
            return []

        ranked = sorted(momentum, key=momentum.get, reverse=True)  # type: ignore[arg-type]
        top_symbols = set(ranked[:self.top_n])

        signals: list[Signal] = []
        for sym, ret in momentum.items():
            if sym in top_symbols and ret > 0:
                strength = min(ret / 0.20, 1.0)
                signals.append(Signal(sym, "buy", strength=strength,
                                      confidence=0.55, expected_return=ret,
                                      reason=f"{self.lookback_days}d momentum: {ret*100:.1f}%"))
            elif sym not in top_symbols and ret < 0:
                signals.append(Signal(sym, "sell", strength=0.5,
                                      confidence=0.55, expected_return=ret,
                                      reason=f"{self.lookback_days}d momentum negative: {ret*100:.1f}%"))
        return signals

    def get_parameter_space(self) -> ParameterSpace:
        return (ParameterSpace()
                .add_int("lookback_days", 10, 60)
                .add_int("top_n", 2, 6))
