"""Base strategy interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass
class Signal:
    symbol: str
    action: Literal["buy", "sell", "hold"]
    strength: float      # 0.0–1.0; used by risk manager for position sizing
    reason: str          # human-readable explanation


class BaseStrategy(ABC):
    """All strategies implement generate_signals and return a list of Signal objects."""

    @abstractmethod
    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        """
        Args:
            data: {symbol: OHLCV DataFrame} for every symbol in the universe.
        Returns:
            List of Signal objects (one per symbol that has a non-hold signal).
        """
        ...
