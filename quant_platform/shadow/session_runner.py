"""Shadow session runner.

run_shadow_step() executes one forward simulation day for a shadow session:
  1. Load session + candidate, reconstruct broker state from persisted fills/positions.
  2. Evaluate signals on the latest available market bar (same engine as paper trading).
  3. Idempotency check — skip if a PnL snapshot already exists for that date.
  4. Route BUY / SELL through ShadowBrokerAdapter (simulated fills only).
  5. Persist a daily PnL snapshot.

No IBKR paper or live broker API is ever called from this module — only
ShadowBroker / ShadowBrokerAdapter, which persist to the shadow_* tables.
"""
from __future__ import annotations

import logging

from ..core import database
from ..execution.adapters import ShadowBrokerAdapter
from ..execution.brokers.base import OrderSide, OrderStatus
from ..paper_trading.signal_evaluator import evaluate_signals

logger = logging.getLogger(__name__)

_DEFAULT_MAX_POSITION_PCT = 0.10


def _reconstruct_broker(adapter: ShadowBrokerAdapter, session: dict) -> None:
    """Rebuild the adapter's in-memory ShadowBroker cash/positions from DB history.

    ShadowBroker only holds state in memory, so a fresh instance must be
    replayed from the persisted fills + positions before it can accept new
    orders for a session that has already been running for several days.
    """
    broker = adapter._shadow
    session_id = session["session_id"]

    cash = float(session.get("starting_capital", 100_000.0))
    for fill in database.get_shadow_fills(session_id):
        qty   = float(fill.get("quantity", 0) or 0)
        price = float(fill.get("fill_price", 0) or 0)
        comm  = float(fill.get("commission", 0) or 0)
        if fill.get("side") == OrderSide.BUY.value:
            cash -= price * qty + comm
        else:
            cash += price * qty - comm
    broker.cash = cash

    broker._positions = {
        p["symbol"]: {"qty": float(p["quantity"]), "avg_cost": float(p["avg_cost"])}
        for p in database.get_shadow_positions(session_id)
        if float(p.get("quantity", 0) or 0) > 1e-9
    }


def run_shadow_step(session_id: str) -> dict:
    """Run one forward simulation step for a shadow session. Returns a step-summary dict."""
    session = database.get_shadow_session(session_id)
    if not session:
        raise ValueError(f"Shadow session {session_id!r} not found")
    if session["status"] != "active":
        raise ValueError(f"Shadow session {session_id!r} is {session['status']!r} — must be active")

    candidate = database.get_strategy_candidate(session["strategy_id"])
    if not candidate:
        raise ValueError(f"Candidate {session['strategy_id']!r} not found")

    # ── 1. Reconstruct broker + open positions (adapted to paper-position shape) ──
    adapter = ShadowBrokerAdapter(
        session_id=session_id,
        starting_capital=float(session.get("starting_capital", 100_000.0)),
        commission_rate=float(session.get("commission_rate", 0.001)),
        slippage_pct=float(session.get("slippage_pct", 0.001)),
    )
    _reconstruct_broker(adapter, session)

    open_positions = [
        {"symbol": sym, "quantity": pos["qty"], "avg_entry_price": pos["avg_cost"], "status": "OPEN"}
        for sym, pos in adapter._shadow._positions.items()
    ]

    # ── 2. Evaluate signals ────────────────────────────────────────────────────
    try:
        signals, current_prices, sim_date, fetch_failures = evaluate_signals(candidate, open_positions)
    except Exception:
        logger.exception("[shadow session %s] signal evaluation failed", session_id)
        signals, current_prices, sim_date, fetch_failures = [], {}, None, []

    if sim_date is None:
        detail = (
            f"{len(fetch_failures)} symbol(s) failed to fetch market data"
            if fetch_failures else "Market data evaluation failed"
        )
        return {
            "session_id": session_id, "date": None, "error": "No market data available",
            "detail": detail, "signals": 0, "orders": 0,
        }

    # ── 3. Idempotency — one snapshot per calendar date ───────────────────────
    if any(s.get("date") == sim_date for s in database.get_shadow_pnl_snapshots(session_id)):
        return {"session_id": session_id, "date": sim_date, "already_ran": True, "signals": 0, "orders": 0}

    adapter.update_prices(current_prices)

    # ── 4. Route signals through ShadowBrokerAdapter ──────────────────────────
    n_orders = 0
    for sig in signals:
        if sig.get("signal_date") != sim_date:
            continue
        symbol = sig["symbol"]
        price  = current_prices.get(symbol, 0.0)
        if price <= 0:
            continue

        if sig["signal_type"] == "BUY":
            account = adapter.get_account()
            budget  = account.equity * _DEFAULT_MAX_POSITION_PCT
            qty     = int(budget // price)
            if qty <= 0:
                continue
            order = adapter.place_order(symbol=symbol, side=OrderSide.BUY, quantity=qty)
            if order.status == OrderStatus.FILLED:
                n_orders += 1

        elif sig["signal_type"] == "SELL":
            pos = adapter._shadow._positions.get(symbol)
            if not pos or pos["qty"] <= 0:
                continue
            order = adapter.place_order(symbol=symbol, side=OrderSide.SELL, quantity=pos["qty"])
            if order.status == OrderStatus.FILLED:
                n_orders += 1

    # ── 5. Daily PnL snapshot ──────────────────────────────────────────────────
    adapter._shadow.record_pnl_snapshot(sim_date)

    logger.info(
        "[shadow session %s] step %s — signals=%d orders=%d",
        session_id, sim_date, len(signals), n_orders,
    )
    return {
        "session_id": session_id,
        "date":       sim_date,
        "signals":    len(signals),
        "orders":     n_orders,
    }
