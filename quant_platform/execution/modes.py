"""Trading mode enum shared across the execution layer."""

from enum import StrEnum


class TradingMode(StrEnum):
    BACKTEST = "backtest"
    PAPER    = "paper"
    SHADOW   = "shadow"
    LIVE     = "live"
