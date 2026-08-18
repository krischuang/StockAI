"""Multi-Asset Rotation strategy: rotate into top-N assets by blended momentum."""

import pandas as pd

from .base import BaseStrategy, Signal

# Lookback windows in trading days
_LOOKBACKS = [21, 63, 126, 252]


class MultiAssetRotationStrategy(BaseStrategy):
    """
    Score each asset by the simple average of its 1, 3, 6, and 12-month returns.
    Hold the top_n assets equally weighted. Generate BUY for new entrants,
    SELL for assets that dropped out of the top_n.
    """

    def __init__(self, top_n: int = 5, lookback_days: int = 252):
        self.top_n = top_n
        self.lookback_days = lookback_days

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        if not data:
            return []

        scores: dict[str, float] = {}
        for symbol, df in data.items():
            lookbacks = [lb for lb in _LOOKBACKS if len(df) >= lb + 1]
            if not lookbacks:
                continue
            rets = []
            for lb in lookbacks:
                start = float(df["close"].iloc[-lb - 1])
                end = float(df["close"].iloc[-1])
                if start > 0:
                    rets.append((end / start) - 1.0)
            if rets:
                scores[symbol] = sum(rets) / len(rets)

        if not scores:
            return []

        ranked = sorted(scores, key=lambda s: scores[s], reverse=True)
        top = set(ranked[: self.top_n])

        signals: list[Signal] = []
        for symbol, score in scores.items():
            if symbol in top and score > 0:
                rank = ranked.index(symbol) + 1
                strength = min(1.0, 0.4 + score * 2)
                signals.append(Signal(
                    symbol, "buy", strength,
                    f"Rank #{rank} with avg momentum {score:.1%}",
                ))
            else:
                reason = ("Negative momentum" if score <= 0
                          else f"Rank #{ranked.index(symbol) + 1} outside top {self.top_n}")
                signals.append(Signal(symbol, "sell", 0.7, reason))

        return signals
