"""
Position sizing for IBKR paper-account order generation.

This is intentionally minimal — a simple percent-of-equity sizer, mirroring
the same approach already used by paper_trading/execution_engine.py.
SafetyGuardrails (execution/safety.py) remains the hard risk-limit enforcement
layer; this module only decides *how big* a candidate order should be before
it reaches ExecutionService.submit(), which validates it.
"""
from __future__ import annotations

import math


def size_target_position(
    equity: float,
    price: float,
    max_position_pct: float = 0.10,
) -> int:
    """
    Return the whole-share target position size for one symbol.

    IBKR paper orders are real (simulated-fill) broker orders, so unlike
    internal paper trading, fractional shares are not used — quantity is
    always a non-negative integer.
    """
    if price <= 0 or equity <= 0:
        return 0
    budget = equity * max_position_pct
    return max(0, math.floor(budget / price))
