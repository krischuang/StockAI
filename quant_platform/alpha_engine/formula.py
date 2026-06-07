"""
Alpha formula DSL — expression tree for cross-sectional alpha signals.

A formula is a tree of Nodes.  Leaf nodes are factors (OHLCV-derived);
internal nodes are operators (cross-sectional, time-series, or binary).

Canonical string examples
─────────────────────────
  rank(returns)
  zscore(ts_mean(returns, 20))
  subtract(rank(momentum_60), rank(volatility_20))
  ts_corr(volume, returns, 10)
  multiply(rank(ts_delta(volume, 5)), rank(returns))
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ── Factor definitions ────────────────────────────────────────────────────────

#  name → list of valid windows (None = no window param)
FACTOR_WINDOWS: dict[str, list[int] | None] = {
    "close":         None,
    "open":          None,
    "high":          None,
    "low":           None,
    "volume":        None,
    "returns":       None,
    "volume_change": None,
    "momentum":      [5, 10, 20, 60, 120],
    "volatility":    [10, 20, 60],
    "rsi":           [14],
    "ma_dist":       [10, 20, 50],
}

FACTOR_NAMES: frozenset[str] = frozenset(FACTOR_WINDOWS.keys())

FACTOR_DESCRIPTIONS: dict[str, str] = {
    "close":         "Closing price",
    "open":          "Opening price",
    "high":          "Daily high",
    "low":           "Daily low",
    "volume":        "Volume",
    "returns":       "1-day return",
    "volume_change": "1-day volume change",
    "momentum":      "N-day price return",
    "volatility":    "N-day realised vol",
    "rsi":           "Relative Strength Index",
    "ma_dist":       "Distance from N-day moving average",
}

# ── Operator definitions ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class OpDef:
    arity: int                 # number of sub-tree arguments
    windows: list[int] | None  # valid window sizes; None = no window
    desc: str
    weight: float = 1.0        # sampling weight for random generation

OPERATOR_DEFS: dict[str, OpDef] = {
    # Cross-sectional — no window
    "rank":     OpDef(1, None, "Cross-sectional percentile rank (0–1)", 3.0),
    "zscore":   OpDef(1, None, "Cross-sectional z-score", 2.0),
    "neg":      OpDef(1, None, "Negate",   1.0),
    "abs":      OpDef(1, None, "Absolute value", 0.5),
    "sign":     OpDef(1, None, "Sign (+1/0/−1)", 0.5),
    # Time-series — unary with window
    "ts_mean":  OpDef(1, [5, 10, 20, 40], "Rolling mean", 2.5),
    "ts_std":   OpDef(1, [5, 10, 20, 40], "Rolling std", 1.5),
    "ts_delta": OpDef(1, [1, 5, 10, 20],  "x − x.shift(n)", 2.0),
    "ts_sum":   OpDef(1, [5, 10, 20],     "Rolling sum", 1.0),
    "delay":    OpDef(1, [1, 5, 10],      "Lag by n days", 0.8),
    # Binary — no window
    "add":      OpDef(2, None, "x + y", 0.8),
    "subtract": OpDef(2, None, "x − y", 2.0),
    "multiply": OpDef(2, None, "x × y", 1.5),
    "divide":   OpDef(2, None, "x / y (safe)", 0.8),
    # Binary time-series
    "ts_corr":  OpDef(2, [10, 20, 30], "Rolling correlation", 1.2),
}

OPERATOR_NAMES: frozenset[str] = frozenset(OPERATOR_DEFS.keys())


# ── Node ──────────────────────────────────────────────────────────────────────

@dataclass
class Node:
    name: str
    args: list[Node] = field(default_factory=list)
    window: int | None = None

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def is_factor(self) -> bool:
        return self.name in FACTOR_NAMES

    @property
    def is_operator(self) -> bool:
        return self.name in OPERATOR_NAMES

    # ── String representation ────────────────────────────────────────────────

    def to_string(self) -> str:
        if self.is_factor:
            return f"{self.name}_{self.window}" if self.window else self.name
        arg_parts = [a.to_string() for a in self.args]
        if self.window is not None:
            arg_parts.append(str(self.window))
        return f"{self.name}({', '.join(arg_parts)})"

    def __str__(self) -> str:
        return self.to_string()

    # ── Metrics ──────────────────────────────────────────────────────────────

    def complexity(self) -> int:
        """Total node count (operators + factors)."""
        return 1 + sum(a.complexity() for a in self.args)

    def depth(self) -> int:
        if not self.args:
            return 0
        return 1 + max(a.depth() for a in self.args)

    def operator_count(self) -> int:
        count = 0 if self.is_factor else 1
        return count + sum(a.operator_count() for a in self.args)

    def all_factors(self) -> list[str]:
        if self.is_factor:
            return [self.to_string()]
        return [f for a in self.args for f in a.all_factors()]
