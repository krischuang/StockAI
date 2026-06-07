from .base import BaseStrategy, Signal
from .connors_rsi import ConnorsRSIStrategy
from .donchian_breakout import DonchianBreakoutStrategy
from .dual_momentum import DualMomentumStrategy
from .ma_crossover import MACrossoverStrategy
from .momentum import MomentumStrategy
from .multi_asset_rotation import MultiAssetRotationStrategy
from .risk_parity_strategy import RiskParityStrategy
from .rsi_mean_reversion import RSIMeanReversionStrategy
from .supertrend import SuperTrendStrategy
from .trend_following import TrendFollowingStrategy

REGISTRY: dict[str, type[BaseStrategy]] = {
    "ma_crossover": MACrossoverStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "momentum": MomentumStrategy,
    "dual_momentum": DualMomentumStrategy,
    "multi_asset_rotation": MultiAssetRotationStrategy,
    "risk_parity": RiskParityStrategy,
    "trend_following": TrendFollowingStrategy,
    "connors_rsi": ConnorsRSIStrategy,
    "donchian_breakout": DonchianBreakoutStrategy,
    "supertrend": SuperTrendStrategy,
}

__all__ = [
    "Signal",
    "BaseStrategy",
    "MACrossoverStrategy",
    "RSIMeanReversionStrategy",
    "MomentumStrategy",
    "DualMomentumStrategy",
    "MultiAssetRotationStrategy",
    "RiskParityStrategy",
    "TrendFollowingStrategy",
    "ConnorsRSIStrategy",
    "DonchianBreakoutStrategy",
    "SuperTrendStrategy",
    "REGISTRY",
]
