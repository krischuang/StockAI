"""Paper trading session runner.

run_step() executes one forward simulation day:
  1. Load session, candidate, open positions.
  2. Evaluate signals on latest available market bar.
  3. Idempotency check — skip if already ran for that date.
  4. Simulate BUY / SELL orders with fees and slippage.
  5. Update positions, cash, equity.
  6. Append equity-curve point.
  7. Recalculate session metrics + degradation flag.

No broker API is called.  All execution is fully simulated.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime

from ..core import database
from .definitions import SessionStatus
from .execution_engine import simulate_buy, simulate_sell
from .metrics_engine import compute_degradation, compute_session_metrics
from .signal_evaluator import evaluate_signals

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.utcnow().isoformat()


def run_step(session_id: str) -> dict:
    """
    Run one forward simulation step for a paper trading session.
    Returns a step-summary dict.
    """
    session = database.get_paper_session(session_id)
    if not session:
        raise ValueError(f"Session {session_id!r} not found")
    if session["status"] not in (SessionStatus.ACTIVE.value,):
        raise ValueError(
            f"Session {session_id!r} is {session['status']!r} — must be ACTIVE"
        )

    candidate = database.get_strategy_candidate(session["strategy_candidate_id"])
    if not candidate:
        raise ValueError(f"Candidate {session['strategy_candidate_id']!r} not found")

    config_raw     = session.get("config") or {}
    config         = config_raw if isinstance(config_raw, dict) else json.loads(config_raw)
    open_positions = database.get_paper_positions(session_id, status="OPEN")

    # ── 1. Evaluate signals ───────────────────────────────────────────────────
    try:
        signals, current_prices, sim_date, fetch_failures = evaluate_signals(candidate, open_positions)
    except Exception:
        logger.exception("[session %s] signal evaluation failed", session_id)
        signals, current_prices, sim_date, fetch_failures = [], {}, None, []

    if sim_date is None:
        if fetch_failures:
            detail = (
                f"{len(fetch_failures)} symbol(s) failed to fetch market data: "
                f"{', '.join(fetch_failures[:5])}"
                + (" …" if len(fetch_failures) > 5 else "")
            )
        else:
            detail = "Market data evaluation failed — check server logs for details"
        database.update_paper_session(session_id, {"last_error": detail, "updated_at": _now()})
        return {
            "session_id":    session_id,
            "date":          None,
            "error":         "No market data available",
            "detail":        detail,
            "fetch_failures": fetch_failures,
            "signals":       0,
            "orders":        0,
        }

    # ── 2. Idempotency check ──────────────────────────────────────────────────
    if database.get_paper_equity_by_date(session_id, sim_date):
        return {"session_id": session_id, "date": sim_date,
                "already_ran": True, "signals": 0, "orders": 0, "trades": 0,
                "equity": float(session.get("current_equity", 0))}

    # ── 3. Deduplicate signals against already-stored ones for this date ──────
    existing_keys = {
        (s["symbol"], s["signal_type"])
        for s in database.get_paper_signals_by_date(session_id, sim_date)
    }

    pos_by_symbol = {p["symbol"]: p for p in open_positions if p["status"] == "OPEN"}
    cash          = float(session.get("current_cash", session.get("initial_cash", 100_000)))
    initial_cash  = float(session.get("initial_cash", cash))

    n_new_signals  = 0
    n_orders       = 0
    n_trades       = 0
    n_new_pos      = 0

    for sig in signals:
        key = (sig["symbol"], sig["signal_type"])
        if key in existing_keys:
            continue
        if sig["signal_date"] != sim_date:
            continue

        # Persist signal
        sig_id  = str(uuid.uuid4())
        sig_row = {
            "id":                    sig_id,
            "session_id":            session_id,
            "strategy_candidate_id": candidate["id"],
            "symbol":                sig["symbol"],
            "signal_date":           sig["signal_date"],
            "signal_type":           sig["signal_type"],
            "signal_strength":       sig.get("signal_strength", 1.0),
            "reason":                sig.get("reason", ""),
            "raw_indicators_json":   json.dumps(sig.get("raw_indicators", {})),
            "created_at":            _now(),
        }
        database.save_paper_signal(sig_row)
        n_new_signals += 1
        existing_keys.add(key)

        # Current equity for sizing
        mkt_value      = sum(
            float(p.get("quantity", 0)) * float(p.get("current_price", p.get("avg_entry_price", 0)))
            for p in pos_by_symbol.values()
        )
        current_equity = cash + mkt_value

        # ── BUY ───────────────────────────────────────────────────────────────
        if sig["signal_type"] == "BUY":
            order, position = simulate_buy(
                sig, cash, current_equity, list(pos_by_symbol.values()), config
            )
            order["session_id"] = session_id
            order["signal_id"]  = sig_id
            database.save_paper_order(order)
            n_orders += 1

            if order["status"] == "FILLED" and position:
                position["session_id"] = session_id
                database.save_paper_position(position)
                pos_by_symbol[sig["symbol"]] = position
                cash -= order["filled_price"] * order["quantity"] + order["simulated_fee"]
                n_new_pos += 1

        # ── SELL ──────────────────────────────────────────────────────────────
        elif sig["signal_type"] == "SELL":
            pos = pos_by_symbol.get(sig["symbol"])
            if not pos:
                continue
            order, trade = simulate_sell(sig, pos, config)
            order["session_id"] = session_id
            order["signal_id"]  = sig_id
            trade["session_id"] = session_id
            database.save_paper_order(order)
            database.save_paper_trade(trade)
            n_orders += 1
            n_trades += 1

            if order["status"] == "FILLED":
                proceeds = order["filled_price"] * order["quantity"] - order["simulated_fee"]
                cash += proceeds
                database.update_paper_position(pos["id"], {
                    "status":       "CLOSED",
                    "closed_at":    _now(),
                    "realized_pnl": trade["net_pnl"],
                    "updated_at":   _now(),
                })
                del pos_by_symbol[sig["symbol"]]

    # ── 4. Update unrealised PnL on all remaining open positions ─────────────
    total_unrealised = 0.0
    for sym, pos in pos_by_symbol.items():
        price = current_prices.get(sym, float(pos.get("current_price", pos.get("avg_entry_price", 0))))
        qty   = float(pos.get("quantity", 0))
        entry = float(pos.get("avg_entry_price", 0))
        unreal = (price - entry) * qty
        total_unrealised += unreal
        database.update_paper_position(pos["id"], {
            "current_price":  price,
            "market_value":   qty * price,
            "unrealized_pnl": unreal,
            "updated_at":     _now(),
        })

    # ── 5. Equity snapshot ────────────────────────────────────────────────────
    mkt_value_total = sum(
        float(p.get("quantity", 0)) * float(current_prices.get(p["symbol"], p.get("current_price", p.get("avg_entry_price", 0))))
        for p in pos_by_symbol.values()
    )
    current_equity = cash + mkt_value_total
    all_trades     = database.get_paper_trades(session_id)
    realized_pnl   = sum(float(t.get("net_pnl", 0)) for t in all_trades)

    eq_point = {
        "id":            str(uuid.uuid4()),
        "session_id":    session_id,
        "date":          sim_date,
        "cash":          round(cash,              2),
        "equity":        round(current_equity,    2),
        "realized_pnl":  round(realized_pnl,      2),
        "unrealized_pnl": round(total_unrealised, 2),
        "drawdown":      0.0,
        "created_at":    _now(),
    }
    database.save_paper_equity_point(eq_point)

    # ── 6. Recompute session metrics + degradation ────────────────────────────
    metrics     = compute_session_metrics(session_id, current_equity, initial_cash)
    degradation = compute_degradation(metrics, candidate)
    total_return = (current_equity - initial_cash) / initial_cash if initial_cash else 0.0

    database.update_paper_session(session_id, {
        "current_cash":    round(cash,           2),
        "current_equity":  round(current_equity, 2),
        "realized_pnl":    round(realized_pnl,   2),
        "unrealized_pnl":  round(total_unrealised, 2),
        "total_return":    round(total_return,    6),
        "max_drawdown":    round(metrics.get("max_drawdown", 0.0), 6),
        "sharpe":          round(metrics.get("sharpe",       0.0), 4),
        "win_rate":        round(metrics.get("win_rate",     0.0), 4),
        "profit_factor":   round(metrics.get("profit_factor", 0.0), 4),
        "avg_trade_return": round(metrics.get("avg_trade_return", 0.0), 6),
        "avg_holding_days": round(metrics.get("avg_holding_days", 0.0), 2),
        "total_trades":    len(all_trades),
        "degradation":     degradation,
        "last_step_at":    _now(),
        "last_error":      "",
        "updated_at":      _now(),
    })

    logger.info(
        "[session %s] step %s — sigs=%d orders=%d trades=%d equity=%.2f degrad=%s",
        session_id, sim_date, n_new_signals, n_orders, n_trades, current_equity, degradation,
    )

    return {
        "session_id":    session_id,
        "date":          sim_date,
        "signals":       n_new_signals,
        "orders":        n_orders,
        "trades":        n_trades,
        "new_positions": n_new_pos,
        "cash":          round(cash,           2),
        "equity":        round(current_equity, 2),
        "degradation":   degradation,
    }
