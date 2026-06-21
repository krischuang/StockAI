"""
Centralized Factor Registry.

All factors available in the alpha DSL are registered here with metadata.
Strategies and the alpha generator query this registry to enumerate usable
building blocks rather than hard-coding names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Callable


class FactorCategory(StrEnum):
    PRICE      = "price"
    RETURNS    = "returns"
    VOLUME     = "volume"
    VOLATILITY = "volatility"
    MOMENTUM   = "momentum"
    TREND      = "trend"
    MEAN_REV   = "mean_reversion"
    LIQUIDITY  = "liquidity"
    BREADTH    = "breadth"
    RISK       = "risk"
    RELATIVE   = "relative"
    TECHNICAL  = "technical"


@dataclass(frozen=True)
class FactorMeta:
    name: str
    category: FactorCategory
    description: str
    windows: list[int] | None       # None = no window parameter
    is_cross_sectional: bool = False # True = output is relative to universe
    unit: str = "raw"               # "raw", "pct", "ratio", "zscore", "rank"


@dataclass(frozen=True)
class OperatorMeta:
    name: str
    description: str
    arity: int                       # number of sub-expression arguments
    windows: list[int] | None
    cost: float = 1.0               # relative complexity cost


# ── Factor registry ───────────────────────────────────────────────────────────

_FACTORS: list[FactorMeta] = [
    # Price
    FactorMeta("close",          FactorCategory.PRICE,      "Closing price",                            None,              unit="raw"),
    FactorMeta("open",           FactorCategory.PRICE,      "Opening price",                            None,              unit="raw"),
    FactorMeta("high",           FactorCategory.PRICE,      "Daily high",                               None,              unit="raw"),
    FactorMeta("low",            FactorCategory.PRICE,      "Daily low",                                None,              unit="raw"),
    # Returns
    FactorMeta("returns",        FactorCategory.RETURNS,    "1-day log return",                         None,              unit="pct"),
    # Volume
    FactorMeta("volume",         FactorCategory.VOLUME,     "Raw share volume",                         None,              unit="raw"),
    FactorMeta("volume_change",  FactorCategory.VOLUME,     "1-day volume change",                      None,              unit="pct"),
    # Volatility
    FactorMeta("volatility",     FactorCategory.VOLATILITY, "Realised vol over N days",                 [10, 20, 60],      unit="pct"),
    FactorMeta("atr",            FactorCategory.VOLATILITY, "Average True Range",                       [7, 14, 21],       unit="raw"),
    # Momentum
    FactorMeta("momentum",       FactorCategory.MOMENTUM,   "N-day price return",                       [5, 10, 20, 60, 120], unit="pct"),
    FactorMeta("rsi",            FactorCategory.TECHNICAL,  "Relative Strength Index",                  [7, 14, 21],       unit="ratio"),
    FactorMeta("ma_dist",        FactorCategory.TREND,      "Distance from N-day moving average",       [10, 20, 50],      unit="pct"),
    # Trend
    FactorMeta("trend",          FactorCategory.TREND,      "Linear regression slope of price",         [10, 20, 60],      unit="raw"),
    # Relative strength
    FactorMeta("relative_strength", FactorCategory.RELATIVE, "N-day return vs universe average",       [5, 10, 20, 60],   is_cross_sectional=True, unit="pct"),
    # Mean reversion
    FactorMeta("mean_reversion", FactorCategory.MEAN_REV,  "Negative z-score of returns (oversold→+)", [5, 10, 20],       is_cross_sectional=True, unit="zscore"),
    # VWAP
    FactorMeta("vwap_dev",       FactorCategory.TECHNICAL,  "Deviation from N-day rolling VWAP",       [5, 10, 20],       unit="pct"),
    # Liquidity
    FactorMeta("liquidity",      FactorCategory.LIQUIDITY,  "Dollar volume (close × volume)",           None,              unit="raw"),
    # Risk
    FactorMeta("drawdown",       FactorCategory.RISK,       "Rolling max drawdown over N days",         [20, 60],          unit="pct"),
    # Breadth
    FactorMeta("market_breadth", FactorCategory.BREADTH,    "Fraction of universe above N-day MA",     [20, 50, 200],     is_cross_sectional=True, unit="ratio"),
]

# ── Operator registry ─────────────────────────────────────────────────────────

_OPERATORS: list[OperatorMeta] = [
    # Cross-sectional
    OperatorMeta("rank",         "Cross-sectional percentile rank (0–1)", 1, None,         cost=3.0),
    OperatorMeta("zscore",       "Cross-sectional z-score",               1, None,         cost=2.0),
    OperatorMeta("neg",          "Negate",                                1, None,         cost=0.5),
    OperatorMeta("abs",          "Absolute value",                        1, None,         cost=0.5),
    OperatorMeta("sign",         "Sign (+1/0/−1)",                        1, None,         cost=0.5),
    # Time-series unary
    OperatorMeta("ts_mean",      "Rolling mean",                          1, [5,10,20,40], cost=2.5),
    OperatorMeta("ts_std",       "Rolling standard deviation",            1, [5,10,20,40], cost=1.5),
    OperatorMeta("ts_max",       "Rolling maximum",                       1, [5,10,20,40], cost=1.2),
    OperatorMeta("ts_min",       "Rolling minimum",                       1, [5,10,20,40], cost=1.2),
    OperatorMeta("ts_delta",     "x − x.shift(n)",                        1, [1,5,10,20],  cost=2.0),
    OperatorMeta("ts_sum",       "Rolling sum",                           1, [5,10,20],    cost=1.0),
    OperatorMeta("delay",        "Lag by n periods",                      1, [1,5,10],     cost=0.8),
    OperatorMeta("decay_linear", "Linear-decay weighted sum",             1, [5,10,20,30], cost=2.0),
    # Binary
    OperatorMeta("add",          "x + y",                                 2, None,         cost=0.8),
    OperatorMeta("subtract",     "x − y",                                 2, None,         cost=2.0),
    OperatorMeta("multiply",     "x × y",                                 2, None,         cost=1.5),
    OperatorMeta("divide",       "x / y (safe, no div-by-zero)",          2, None,         cost=0.8),
    # Binary time-series
    OperatorMeta("ts_corr",      "Rolling correlation",                   2, [10,20,30],   cost=1.2),
]


# ── Public API ────────────────────────────────────────────────────────────────

class FactorRegistry:
    """
    Queryable registry of all factors and operators.

    In normal usage, import the module-level singleton:
        from quant_platform.factors.registry import REGISTRY
    """

    def __init__(
        self,
        factors: list[FactorMeta],
        operators: list[OperatorMeta],
    ) -> None:
        self._factors:   dict[str, FactorMeta]   = {f.name: f for f in factors}
        self._operators: dict[str, OperatorMeta] = {o.name: o for o in operators}

    # Factors
    def all_factors(self) -> list[FactorMeta]:
        return list(self._factors.values())

    def factors_by_category(self, category: FactorCategory) -> list[FactorMeta]:
        return [f for f in self._factors.values() if f.category == category]

    def get_factor(self, name: str) -> FactorMeta | None:
        return self._factors.get(name)

    def factor_names(self) -> list[str]:
        return list(self._factors.keys())

    def windowed_factor_names(self) -> list[str]:
        return [f.name for f in self._factors.values() if f.windows]

    def cross_sectional_factors(self) -> list[str]:
        return [f.name for f in self._factors.values() if f.is_cross_sectional]

    # Operators
    def all_operators(self) -> list[OperatorMeta]:
        return list(self._operators.values())

    def get_operator(self, name: str) -> OperatorMeta | None:
        return self._operators.get(name)

    def operator_names(self) -> list[str]:
        return list(self._operators.keys())

    def unary_operators(self) -> list[str]:
        return [o.name for o in self._operators.values() if o.arity == 1]

    def binary_operators(self) -> list[str]:
        return [o.name for o in self._operators.values() if o.arity == 2]

    # Summary
    def describe(self) -> dict:
        categories: dict[str, list[str]] = {}
        for f in self._factors.values():
            categories.setdefault(f.category.value, []).append(f.name)
        return {
            "n_factors": len(self._factors),
            "n_operators": len(self._operators),
            "categories": categories,
            "factor_names": self.factor_names(),
            "operator_names": self.operator_names(),
        }


# Module-level singleton
REGISTRY = FactorRegistry(_FACTORS, _OPERATORS)
