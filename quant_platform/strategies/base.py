"""Abstract base class and core data types for all strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Signal:
    symbol: str
    action: str          # 'buy' | 'sell' | 'hold'
    strength: float      # conviction 0–1
    confidence: float    # model confidence 0–1
    expected_return: float  # annualised expected return
    reason: str = ""

    def __post_init__(self) -> None:
        if self.action not in ("buy", "sell", "hold"):
            raise ValueError(f"Invalid action: {self.action}")
        self.strength = max(0.0, min(1.0, self.strength))
        self.confidence = max(0.0, min(1.0, self.confidence))


@dataclass
class ParameterSpace:
    """Defines the search space for parameter optimisation."""
    params: dict[str, tuple[float, float, float | None]] = field(default_factory=dict)
    # key → (min_val, max_val, step)  step=None means continuous

    def add_int(self, name: str, low: int, high: int) -> "ParameterSpace":
        self.params[name] = (low, high, 1)
        return self

    def add_float(self, name: str, low: float, high: float) -> "ParameterSpace":
        self.params[name] = (low, high, None)
        return self

    def add_categorical(self, name: str, choices: list) -> "ParameterSpace":
        self.params[name] = choices  # type: ignore[assignment]
        return self


class BaseStrategy(ABC):
    """
    All strategies must subclass this. The research pipeline calls
    generate_signals() after slicing data to prevent look-ahead.
    """

    name: str = "unnamed"
    version: str = "1.0"

    def __init__(self, **params: Any) -> None:
        self._params: dict[str, Any] = params
        self.configure(**params)

    def configure(self, **params: Any) -> None:
        """Apply parameters. Override to add validation."""
        for k, v in params.items():
            setattr(self, k, v)

    @abstractmethod
    def generate_signals(self, data: dict[str, pd.DataFrame]) -> list[Signal]:
        """
        Given a dict of symbol → OHLCV DataFrame (index = DatetimeIndex,
        cols = open, high, low, close, volume), return signals.

        The backtester guarantees no look-ahead: data[sym] contains only
        bars up to and including the current simulation date.
        """

    @abstractmethod
    def get_parameter_space(self) -> ParameterSpace:
        """Return the search space for parameter optimisation."""

    def get_parameters(self) -> dict[str, Any]:
        return dict(self._params)

    def set_parameters(self, params: dict[str, Any]) -> None:
        self._params = params
        self.configure(**params)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._params})"
