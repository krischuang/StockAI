"""
Central registry of all live strategies.

To register a new strategy:
  1. Subclass BaseStrategy in this package
  2. Add it to REGISTRY below

The research pipeline, AI agent, and execution engine all reference REGISTRY.
"""

from .base import BaseStrategy
from .examples import MACrossoverStrategy, MomentumStrategy, RSIMeanReversionStrategy

REGISTRY: dict[str, type[BaseStrategy]] = {
    "ma_crossover": MACrossoverStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "momentum": MomentumStrategy,
}
