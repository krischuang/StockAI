from .base import BaseStrategy, Signal
from .ma_crossover import MACrossoverStrategy
from .momentum import MomentumStrategy
from .rsi_mean_reversion import RSIMeanReversionStrategy

REGISTRY: dict[str, type[BaseStrategy]] = {
    "ma_crossover": MACrossoverStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "momentum": MomentumStrategy,
}

__all__ = ["Signal", "BaseStrategy", "MACrossoverStrategy", "RSIMeanReversionStrategy", "MomentumStrategy", "REGISTRY"]
