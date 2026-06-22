"""Simulated order execution for paper trading.

All orders are purely simulated — no broker API is called.
"""
from __future__ import annotations

import logging
import math
import uuid
from datetime import datetime

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.utcnow().isoformat()


# ── Position sizing ───────────────────────────────────────────────────────────

def compute_quantity(
    fill_hint:        float,
    current_cash:     float,
    current_equity:   float,
    n_open_positions: int,
    config:           dict,
) -> float:
    """Return the quantity to buy; 0.0 if the order should be rejected."""
    max_open    = int(  config.get("max_open_positions",   10))
    max_pct     = float(config.get("max_position_pct",     0.10))
    buffer_pct  = float(config.get("min_cash_buffer_pct",  0.05))
    fractional  = bool( config.get("allow_fractional_shares", True))
    fee_rate    = float(config.get("fee_rate",             0.0005))
    slip_rate   = float(config.get("slippage_rate",        0.001))

    if n_open_positions >= max_open:
        return 0.0

    cash_buffer    = current_equity * buffer_pct
    available_cash = current_cash - cash_buffer
    if available_cash <= 0 or fill_hint <= 0:
        return 0.0

    max_alloc      = current_equity * max_pct
    allocation     = min(max_alloc, available_cash)
    cost_per_share = fill_hint * (1.0 + slip_rate + fee_rate)

    qty = allocation / cost_per_share
    if not fractional:
        qty = math.floor(qty)

    return max(0.0, qty)


# ── BUY simulation ────────────────────────────────────────────────────────────

def simulate_buy(
    signal:           dict,
    current_cash:     float,
    current_equity:   float,
    open_positions:   list[dict],
    config:           dict,
) -> tuple[dict, dict | None]:
    """
    Simulate a BUY market order.

    Returns
    -------
    order    : order record (status FILLED or REJECTED)
    position : new position record, or None if rejected
    """
    fill_hint  = float(signal.get("fill_price_hint", 1.0))
    slip_rate  = float(config.get("slippage_rate", 0.001))
    fee_rate   = float(config.get("fee_rate",      0.0005))
    n_open     = len([p for p in open_positions if p.get("status") == "OPEN"])

    qty = compute_quantity(fill_hint, current_cash, current_equity, n_open, config)

    fill_price = fill_hint * (1.0 + slip_rate)
    fee        = fill_hint * qty * fee_rate
    total_cost = fill_price * qty + fee

    order: dict = {
        "id":                str(uuid.uuid4()),
        "symbol":            signal["symbol"],
        "side":              "BUY",
        "order_type":        "MARKET",
        "quantity":          qty,
        "requested_price":   fill_hint,
        "filled_price":      fill_price,
        "simulated_fee":     fee,
        "simulated_slippage": fill_hint * qty * slip_rate,
        "created_at":        _now(),
    }

    if qty <= 0:
        order["status"]        = "REJECTED"
        order["reject_reason"] = "Insufficient cash or max positions reached"
        return order, None

    if total_cost > current_cash:
        order["status"]        = "REJECTED"
        order["reject_reason"] = f"Need {total_cost:.2f}, have {current_cash:.2f}"
        return order, None

    order["status"]    = "FILLED"
    order["filled_at"] = _now()

    position: dict = {
        "id":                str(uuid.uuid4()),
        "symbol":            signal["symbol"],
        "quantity":          qty,
        "avg_entry_price":   fill_price,
        "current_price":     fill_hint,
        "market_value":      qty * fill_hint,
        "unrealized_pnl":    0.0,
        "realized_pnl":      0.0,
        "stop_price":        signal.get("stop_price"),
        "take_profit_price": signal.get("take_profit_price"),
        "max_hold_days":     signal.get("max_hold_days", 20),
        "opened_at":         _now(),
        "updated_at":        _now(),
        "status":            "OPEN",
    }
    return order, position


# ── SELL simulation ───────────────────────────────────────────────────────────

def simulate_sell(
    signal:   dict,
    position: dict,
    config:   dict,
) -> tuple[dict, dict]:
    """
    Simulate a SELL market order closing an existing position.

    Returns
    -------
    order : filled order record
    trade : completed trade record
    """
    fill_hint   = float(signal.get("fill_price_hint", 1.0))
    slip_rate   = float(config.get("slippage_rate", 0.001))
    fee_rate    = float(config.get("fee_rate",      0.0005))
    qty         = float(position.get("quantity",        0))
    entry_price = float(position.get("avg_entry_price", 0))

    fill_price = fill_hint * (1.0 - slip_rate)
    fee        = fill_hint * qty * fee_rate
    gross_pnl  = (fill_price - entry_price) * qty
    net_pnl    = gross_pnl - fee

    try:
        opened       = datetime.fromisoformat(position["opened_at"][:19])
        holding_days = max(0, (datetime.utcnow() - opened).days)
    except Exception:
        holding_days = 0

    order: dict = {
        "id":                str(uuid.uuid4()),
        "symbol":            signal["symbol"],
        "side":              "SELL",
        "order_type":        "MARKET",
        "quantity":          qty,
        "requested_price":   fill_hint,
        "filled_price":      fill_price,
        "simulated_fee":     fee,
        "simulated_slippage": fill_hint * qty * slip_rate,
        "status":            "FILLED",
        "created_at":        _now(),
        "filled_at":         _now(),
    }

    trade: dict = {
        "id":           str(uuid.uuid4()),
        "symbol":       signal["symbol"],
        "side":         "SELL",
        "quantity":     qty,
        "entry_price":  entry_price,
        "exit_price":   fill_price,
        "entry_time":   position.get("opened_at"),
        "exit_time":    _now(),
        "gross_pnl":    round(gross_pnl, 4),
        "net_pnl":      round(net_pnl,   4),
        "fee":          round(fee,        4),
        "slippage":     round(fill_hint * qty * slip_rate, 4),
        "return_pct":   (fill_price - entry_price) / entry_price if entry_price else 0.0,
        "holding_days": holding_days,
        "exit_reason":  signal.get("reason", ""),
        "created_at":   _now(),
    }
    return order, trade
