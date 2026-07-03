"""
Append-only portfolio ledger (Phase 5.0).

materialize_new_fills() is the sole write entry point, called once per
pipeline run from the `portfolio_allocation_and_risk_check` stage — it reads
already-synced state from the *prior* cycle's ibkr_paper_sync/ibkr_reconciliation
steps (this cycle's sync hasn't run yet at this point in the pipeline) and is
fully idempotent:
  - FILL/COMMISSION entries are deduped by order_id (an order already ledgered
    is skipped outright).
  - REALIZED_PNL entries are deduped by a synthetic key derived from
    (strategy_id, symbol, entry_date, exit_date, quantity) — safe to re-run
    FIFO matching over the full fill history every time rather than tracking
    "what's new" separately.
  - UNREALIZED_PNL and the daily equity snapshot are upserted in place, since
    they represent a recomputable snapshot of current state, not an immutable
    historical event.

Realized-PnL matching reuses after_cost_performance._fifo_round_trips() by
import rather than reimplementing FIFO — a bugfix there should not need to be
mirrored here.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from ..analytics.after_cost_performance import _fifo_round_trips
from ..core import database
from ..execution.costs import TransactionCostEngine

ENTRY_CASH_MOVEMENT = "CASH_MOVEMENT"
ENTRY_FILL = "FILL"
ENTRY_COMMISSION = "COMMISSION"
ENTRY_REALIZED_PNL = "REALIZED_PNL"
ENTRY_UNREALIZED_PNL = "UNREALIZED_PNL"
ENTRY_POSITION_CHANGE = "POSITION_CHANGE"
ENTRY_EQUITY_SNAPSHOT = "EQUITY_SNAPSHOT"
ENTRY_FX_COST = "FX_COST"
ENTRY_BORROW_COST = "BORROW_COST"
ENTRY_DIVIDEND_ADJUSTMENT = "DIVIDEND_ADJUSTMENT"  # placeholder — never emitted today


def resolve_current_equity() -> tuple[float, str]:
    """
    Latest known account equity, or the configured fallback if no
    ibkr_account_snapshot exists yet (expected on day 1 / after a DB reset).
    Returns (equity, source) where source is "ibkr_snapshot" or "config_fallback".
    """
    snapshot = database.get_latest_ibkr_account_snapshot()
    if snapshot and float(snapshot.get("equity", 0) or 0) > 0:
        return float(snapshot["equity"]), "ibkr_snapshot"
    cfg = database.get_portfolio_risk_config()
    return float(cfg.get("default_starting_capital", 100_000.0) or 100_000.0), "config_fallback"


def _fill_dedupe_key(entry_type: str, order_id: str) -> str:
    return f"{entry_type}:{order_id}"


def _realized_pnl_dedupe_key(strategy_id: str, symbol: str, entry_date: str, exit_date: str, quantity: float) -> str:
    return f"REALIZED_PNL:{strategy_id}:{symbol}:{entry_date}:{exit_date}:{quantity}"


def _unrealized_dedupe_key(strategy_id: str, symbol: str, trading_date: str) -> str:
    return f"UNREALIZED_PNL:{strategy_id}:{symbol}:{trading_date}"


def materialize_new_fills(job_id: str, trading_date: str) -> dict:
    cost_engine = TransactionCostEngine()
    processed_order_ids = database.get_ledger_processed_order_ids()

    all_orders = database.get_ibkr_paper_orders(status="filled", limit=2000)
    new_orders = [o for o in all_orders if o["id"] not in processed_order_ids]

    fills_recorded = 0
    commissions_recorded = 0

    all_decisions = {d["id"]: d for d in database.get_ibkr_paper_decisions(limit=5000)}

    for order in new_orders:
        decision = all_decisions.get(order.get("decision_id"))
        if not decision or not decision.get("order_side"):
            continue
        strategy_id = order["strategy_id"]
        symbol = order["symbol"]
        side = decision["order_side"]
        quantity = float(decision.get("quantity", 0) or 0)
        price = float(decision.get("estimated_price", 0) or 0)
        if quantity <= 0 or price <= 0:
            continue
        notional = quantity * price
        signed_amount = -notional if side == "buy" else notional

        fill_saved = database.save_portfolio_ledger_entry({
            "entry_type": ENTRY_FILL, "trading_date": order.get("trading_date", trading_date),
            "strategy_id": strategy_id, "symbol": symbol, "order_id": order["id"],
            "quantity": quantity, "price": price, "amount": signed_amount,
            "dedupe_key": _fill_dedupe_key(ENTRY_FILL, order["id"]),
            "metadata": {"side": side},
        })
        if fill_saved:
            fills_recorded += 1

        breakdown = cost_engine.compute(price=price, quantity=quantity, side=side)
        commission_saved = database.save_portfolio_ledger_entry({
            "entry_type": ENTRY_COMMISSION, "trading_date": order.get("trading_date", trading_date),
            "strategy_id": strategy_id, "symbol": symbol, "order_id": order["id"],
            "quantity": quantity, "price": price, "amount": -breakdown.commission,
            "dedupe_key": _fill_dedupe_key(ENTRY_COMMISSION, order["id"]),
            "metadata": {"estimated": True, "note": "IBKR paper fills are not itemized per-order; estimated via TransactionCostEngine"},
        })
        if commission_saved:
            commissions_recorded += 1

    # ── Realized PnL: FIFO-match ALL fills to date per (strategy, symbol). ──
    realized_pnl_entries = 0
    fills_by_strategy_symbol: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for order in all_orders:
        decision = all_decisions.get(order.get("decision_id"))
        if not decision or not decision.get("order_side"):
            continue
        qty = float(decision.get("quantity", 0) or 0)
        price = float(decision.get("estimated_price", 0) or 0)
        if qty <= 0 or price <= 0:
            continue
        key = (order["strategy_id"], order["symbol"])
        fills_by_strategy_symbol[key].append({
            "symbol": order["symbol"], "side": decision["order_side"],
            "quantity": qty, "price": price,
            "date": order.get("submitted_at") or order.get("trading_date") or trading_date,
        })

    open_lots_by_key: dict[tuple[str, str], dict] = {}
    for (strategy_id, symbol), fills in fills_by_strategy_symbol.items():
        round_trips = _fifo_round_trips(fills)
        for trade in round_trips:
            dedupe_key = _realized_pnl_dedupe_key(
                strategy_id, symbol, trade.entry_date, trade.exit_date, trade.quantity,
            )
            saved = database.save_portfolio_ledger_entry({
                "entry_type": ENTRY_REALIZED_PNL, "trading_date": trading_date,
                "strategy_id": strategy_id, "symbol": symbol,
                "quantity": trade.quantity, "price": trade.exit_price, "amount": trade.gross_pnl,
                "dedupe_key": dedupe_key,
                "metadata": {"entry_price": trade.entry_price, "entry_date": trade.entry_date, "exit_date": trade.exit_date},
            })
            if saved:
                realized_pnl_entries += 1

        # Weighted-average open-cost approximation for the remaining position
        # (distinct from the FIFO-exact realized-PnL calc above — a full FIFO
        # open-lot carry would require exposing internal state from
        # _fifo_round_trips, out of scope here).
        total_buy_qty = sum(f["quantity"] for f in fills if f["side"] == "buy")
        total_buy_notional = sum(f["quantity"] * f["price"] for f in fills if f["side"] == "buy")
        total_sell_qty = sum(f["quantity"] for f in fills if f["side"] == "sell")
        remaining_qty = total_buy_qty - total_sell_qty
        if remaining_qty > 1e-9 and total_buy_qty > 0:
            avg_cost = total_buy_notional / total_buy_qty
            open_lots_by_key[(strategy_id, symbol)] = {"quantity": remaining_qty, "avg_cost": avg_cost}

    # ── Unrealized PnL for open positions, vs latest account snapshot's market value. ──
    unrealized_pnl_entries = 0
    latest_snapshot = database.get_latest_ibkr_account_snapshot()
    positions_by_symbol = {}
    if latest_snapshot:
        for p in (latest_snapshot.get("positions") or []):
            if isinstance(p, dict) and p.get("symbol"):
                positions_by_symbol[p["symbol"]] = p

    total_unrealized = 0.0
    for (strategy_id, symbol), lot in open_lots_by_key.items():
        pos = positions_by_symbol.get(symbol)
        market_value = float(pos.get("market_value", 0)) if pos else lot["quantity"] * lot["avg_cost"]
        cost_basis = lot["quantity"] * lot["avg_cost"]
        unrealized = market_value - cost_basis
        total_unrealized += unrealized
        saved = database.save_portfolio_ledger_entry({
            "entry_type": ENTRY_UNREALIZED_PNL, "trading_date": trading_date,
            "strategy_id": strategy_id, "symbol": symbol,
            "quantity": lot["quantity"], "price": lot["avg_cost"], "amount": unrealized,
            "dedupe_key": _unrealized_dedupe_key(strategy_id, symbol, trading_date),
            "metadata": {"market_value": market_value, "cost_basis": cost_basis},
        })
        if saved:
            unrealized_pnl_entries += 1

    # ── Daily equity snapshot (upsert by trading_date). ──
    equity, equity_source = resolve_current_equity()
    cash = float(latest_snapshot.get("cash", equity)) if latest_snapshot else equity
    gross_exposure = sum(
        abs(float(p.get("market_value", 0))) for p in positions_by_symbol.values()
    )
    net_exposure = gross_exposure  # long-only platform today; kept distinct for future shorting

    realized_rows = database.get_portfolio_ledger_entries(entry_type=ENTRY_REALIZED_PNL, limit=100_000)
    realized_pnl_cum = sum(float(r.get("amount", 0) or 0) for r in realized_rows)

    prior_snapshots = database.get_portfolio_equity_snapshots(limit=500)
    prior_equities = [float(s["equity"]) for s in prior_snapshots if s.get("trading_date") != trading_date]
    prev_equity = prior_equities[-1] if prior_equities else equity
    daily_return = (equity - prev_equity) / prev_equity if prev_equity > 0 else 0.0
    peak_equity = max(prior_equities + [equity]) if prior_equities else equity
    drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0

    database.save_portfolio_equity_snapshot({
        "trading_date": trading_date, "equity": equity, "cash": cash,
        "gross_exposure": gross_exposure, "net_exposure": net_exposure,
        "realized_pnl_cum": realized_pnl_cum, "unrealized_pnl": total_unrealized,
        "daily_return": daily_return, "drawdown": drawdown,
    })

    return {
        "fills_processed": fills_recorded,
        "commissions_recorded": commissions_recorded,
        "realized_pnl_entries": realized_pnl_entries,
        "unrealized_pnl_entries": unrealized_pnl_entries,
        "equity_snapshot_updated": True,
        "equity_source": equity_source,
    }


def get_ledger_entries(
    strategy_id: str | None = None, symbol: str | None = None, entry_type: str | None = None,
    start_date: str | None = None, end_date: str | None = None, limit: int = 500,
) -> list[dict]:
    return database.get_portfolio_ledger_entries(
        strategy_id=strategy_id, symbol=symbol, entry_type=entry_type,
        start_date=start_date, end_date=end_date, limit=limit,
    )


def compute_realized_pnl_since(strategy_id: str, since_date: str) -> float:
    rows = database.get_portfolio_ledger_entries(
        strategy_id=strategy_id, entry_type=ENTRY_REALIZED_PNL, start_date=since_date, limit=10_000,
    )
    return sum(float(r.get("amount", 0) or 0) for r in rows)
