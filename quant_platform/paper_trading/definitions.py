"""Paper Trading Phase 4 — enums, constants, and defaults."""
from __future__ import annotations

from enum import Enum


class SessionStatus(str, Enum):
    CREATED   = "CREATED"
    ACTIVE    = "ACTIVE"
    PAUSED    = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED    = "FAILED"


class OrderStatus(str, Enum):
    CREATED  = "CREATED"
    FILLED   = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class SignalType(str, Enum):
    BUY  = "BUY"
    SELL = "SELL"


class PositionStatus(str, Enum):
    OPEN   = "OPEN"
    CLOSED = "CLOSED"


class DegradationStatus(str, Enum):
    OK       = "OK"
    WATCH    = "WATCH"
    DEGRADED = "DEGRADED"


# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_FEE_RATE          = 0.0005   # 0.05%
DEFAULT_SLIPPAGE_RATE     = 0.001    # 0.10%
DEFAULT_MAX_POSITIONS     = 10
DEFAULT_MAX_POSITION_PCT  = 0.10     # 10% of equity per position
DEFAULT_MIN_CASH_BUFFER   = 0.05     # keep 5% cash free
DEFAULT_ALLOW_FRACTIONAL  = True
DEFAULT_INITIAL_CASH      = 100_000.0
DATA_LOOKBACK_DAYS        = 500      # enough warmup for SMA-200 + buffer

DEFAULT_SESSION_CONFIG: dict = {
    "fee_rate":             DEFAULT_FEE_RATE,
    "slippage_rate":        DEFAULT_SLIPPAGE_RATE,
    "max_open_positions":   DEFAULT_MAX_POSITIONS,
    "max_position_pct":     DEFAULT_MAX_POSITION_PCT,
    "min_cash_buffer_pct":  DEFAULT_MIN_CASH_BUFFER,
    "allow_fractional_shares": DEFAULT_ALLOW_FRACTIONAL,
}

# Valid lifecycle transitions for PUT /status
VALID_TRANSITIONS: dict[str, list[str]] = {
    "CREATED":   ["ACTIVE", "FAILED"],
    "ACTIVE":    ["PAUSED", "COMPLETED", "FAILED"],
    "PAUSED":    ["ACTIVE", "COMPLETED", "FAILED"],
    "COMPLETED": [],
    "FAILED":    [],
}
