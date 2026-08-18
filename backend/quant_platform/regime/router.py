"""
P3 - Regime → Strategy Router.

Maps the current market regime to the appropriate alpha strategies.
Automatically activates/deactivates strategies based on regime.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .detector import RegimeType

logger = logging.getLogger(__name__)


@dataclass
class RegimeMapping:
    regime: RegimeType
    primary_strategies: list[str]       # strategy names to activate
    secondary_strategies: list[str]     # optional add-ons
    excluded_strategies: list[str]      # strategies to deactivate
    rationale: str


# ── Default regime → strategy map ─────────────────────────────────────────────
#
# Strategy name format matches the strategy registry keys.
# Platform operators can override or extend this map.

DEFAULT_ROUTING: dict[RegimeType, RegimeMapping] = {
    RegimeType.BULL_TREND: RegimeMapping(
        regime=RegimeType.BULL_TREND,
        primary_strategies=["momentum", "ma_crossover", "trend_following"],
        secondary_strategies=["dual_momentum", "multi_asset_rotation"],
        excluded_strategies=["rsi_mean_reversion", "donchian_breakout"],
        rationale="Trend-following and momentum strategies outperform in sustained bull markets.",
    ),
    RegimeType.BEAR_TREND: RegimeMapping(
        regime=RegimeType.BEAR_TREND,
        primary_strategies=["rsi_mean_reversion", "risk_parity_strategy"],
        secondary_strategies=["supertrend"],
        excluded_strategies=["momentum", "dual_momentum"],
        rationale="Mean-reversion and risk-parity reduce exposure in bear markets.",
    ),
    RegimeType.SIDEWAYS: RegimeMapping(
        regime=RegimeType.SIDEWAYS,
        primary_strategies=["rsi_mean_reversion", "connors_rsi", "ma_crossover"],
        secondary_strategies=["risk_parity_strategy"],
        excluded_strategies=["trend_following", "momentum"],
        rationale="Mean-reversion captures range oscillations in sideways markets.",
    ),
    RegimeType.HIGH_VOLATILITY: RegimeMapping(
        regime=RegimeType.HIGH_VOLATILITY,
        primary_strategies=["risk_parity_strategy", "rsi_mean_reversion"],
        secondary_strategies=[],
        excluded_strategies=["momentum", "trend_following", "donchian_breakout"],
        rationale="Risk-parity normalises volatility exposure; reduce trend-following.",
    ),
    RegimeType.LOW_VOLATILITY: RegimeMapping(
        regime=RegimeType.LOW_VOLATILITY,
        primary_strategies=["momentum", "trend_following", "dual_momentum"],
        secondary_strategies=["ma_crossover", "multi_asset_rotation"],
        excluded_strategies=["risk_parity_strategy"],
        rationale="Low-vol regimes sustain trends; momentum and trend-following thrive.",
    ),
    RegimeType.RISK_ON: RegimeMapping(
        regime=RegimeType.RISK_ON,
        primary_strategies=["momentum", "dual_momentum", "multi_asset_rotation"],
        secondary_strategies=["trend_following", "ma_crossover"],
        excluded_strategies=["rsi_mean_reversion"],
        rationale="Risk-on conditions favour growth-oriented momentum strategies.",
    ),
    RegimeType.RISK_OFF: RegimeMapping(
        regime=RegimeType.RISK_OFF,
        primary_strategies=["rsi_mean_reversion", "risk_parity_strategy"],
        secondary_strategies=["connors_rsi"],
        excluded_strategies=["momentum", "dual_momentum", "trend_following"],
        rationale="Risk-off reduces cyclical exposure; favour defensive mean-reversion.",
    ),
    RegimeType.UNKNOWN: RegimeMapping(
        regime=RegimeType.UNKNOWN,
        primary_strategies=["risk_parity_strategy"],
        secondary_strategies=["rsi_mean_reversion"],
        excluded_strategies=[],
        rationale="Unknown regime — default to risk-parity for balanced exposure.",
    ),
}


class RegimeRouter:
    """
    Routes strategy activation based on the detected market regime.

    Usage
    -----
    router = RegimeRouter()
    routing = router.get_routing(regime_state)
    """

    def __init__(self, custom_mapping: dict[RegimeType, RegimeMapping] | None = None) -> None:
        self._mapping = custom_mapping or DEFAULT_ROUTING

    def get_routing(self, regime: RegimeType) -> RegimeMapping:
        return self._mapping.get(regime, self._mapping[RegimeType.UNKNOWN])

    def get_active_strategies(self, regime: RegimeType) -> list[str]:
        mapping = self.get_routing(regime)
        return mapping.primary_strategies + mapping.secondary_strategies

    def get_excluded_strategies(self, regime: RegimeType) -> list[str]:
        return self.get_routing(regime).excluded_strategies

    def describe(self, regime: RegimeType) -> dict:
        mapping = self.get_routing(regime)
        return {
            "regime": regime.value,
            "primary_strategies": mapping.primary_strategies,
            "secondary_strategies": mapping.secondary_strategies,
            "excluded_strategies": mapping.excluded_strategies,
            "rationale": mapping.rationale,
        }

    def all_mappings(self) -> list[dict]:
        return [self.describe(r) for r in RegimeType]

    def update_mapping(
        self,
        regime: RegimeType,
        primary: list[str] | None = None,
        secondary: list[str] | None = None,
        excluded: list[str] | None = None,
        rationale: str | None = None,
    ) -> None:
        existing = self._mapping.get(regime, DEFAULT_ROUTING.get(regime, RegimeMapping(
            regime=regime, primary_strategies=[], secondary_strategies=[],
            excluded_strategies=[], rationale=""
        )))
        self._mapping[regime] = RegimeMapping(
            regime=regime,
            primary_strategies=primary if primary is not None else existing.primary_strategies,
            secondary_strategies=secondary if secondary is not None else existing.secondary_strategies,
            excluded_strategies=excluded if excluded is not None else existing.excluded_strategies,
            rationale=rationale if rationale is not None else existing.rationale,
        )
