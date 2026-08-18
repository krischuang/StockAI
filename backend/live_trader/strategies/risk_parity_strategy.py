"""Risk Parity strategy: equal risk contribution via inverse-volatility weighting."""

import numpy as np
import pandas as pd

from .base import BaseStrategy, Signal


class RiskParityStrategy(BaseStrategy):
    """
    Compute target weights as 1/σᵢ (normalised). Generate BUY/SELL signals
    when the current implied position deviates materially from the target.
    """

    def __init__(self, vol_window: int = 20, rebalance_threshold: float = 0.05):
        self.vol_window = vol_window
        self.rebalance_threshold = rebalance_threshold

    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        if not data:
            return []

        vols: dict[str, float] = {}
        for symbol, df in data.items():
            if len(df) < self.vol_window + 1:
                continue
            ret = df["close"].pct_change().dropna()
            if len(ret) < self.vol_window:
                continue
            vol = float(ret.iloc[-self.vol_window:].std()) * np.sqrt(252)
            if vol > 1e-6:
                vols[symbol] = vol

        if not vols:
            return []

        inv_vols = {s: 1.0 / v for s, v in vols.items()}
        total = sum(inv_vols.values())
        target_weights = {s: iv / total for s, iv in inv_vols.items()}

        signals: list[Signal] = []
        equal_weight = 1.0 / len(target_weights)
        for symbol, target_w in target_weights.items():
            diff = target_w - equal_weight
            if diff > self.rebalance_threshold:
                strength = min(1.0, diff * 5 + 0.3)
                signals.append(Signal(
                    symbol, "buy", strength,
                    f"Target risk-parity weight {target_w:.1%} (low vol = larger allocation)",
                ))
            elif diff < -self.rebalance_threshold:
                strength = min(1.0, abs(diff) * 5 + 0.3)
                signals.append(Signal(
                    symbol, "sell", strength,
                    f"Target weight {target_w:.1%} below equal weight (high vol = reduce)",
                ))
            else:
                signals.append(Signal(
                    symbol, "buy", 0.3,
                    f"At target risk-parity weight ~{target_w:.1%}",
                ))

        return signals
