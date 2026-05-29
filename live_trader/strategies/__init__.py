from .base import Signal, BaseStrategy
from .ma_crossover import MACrossoverStrategy
from .rsi_mean_reversion import RSIMeanReversionStrategy
from .momentum import MomentumStrategy

REGISTRY: dict[str, type[BaseStrategy]] = {
    "ma_crossover": MACrossoverStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "momentum": MomentumStrategy,
}

__all__ = ["Signal", "BaseStrategy", "MACrossoverStrategy", "RSIMeanReversionStrategy", "MomentumStrategy", "REGISTRY"]
