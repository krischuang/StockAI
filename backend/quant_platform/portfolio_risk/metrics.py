"""
Portfolio-level performance metrics, computed from the append-only ledger and
daily equity snapshots (Phase 5.0) — never from approximate broker snapshots
alone.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core import database
from .ledger import ENTRY_REALIZED_PNL, ENTRY_UNREALIZED_PNL


def compute_equity_curve(start_date: str | None = None, end_date: str | None = None) -> list[dict]:
    snapshots = database.get_portfolio_equity_snapshots(start_date=start_date, end_date=end_date, limit=5000)
    return [
        {
            "trading_date": s["trading_date"], "equity": s["equity"], "cash": s["cash"],
            "gross_exposure": s["gross_exposure"], "net_exposure": s["net_exposure"],
            "realized_pnl_cum": s["realized_pnl_cum"], "unrealized_pnl": s["unrealized_pnl"],
            "daily_return": s["daily_return"], "drawdown": s["drawdown"],
        }
        for s in snapshots
    ]


def compute_portfolio_metrics(lookback_days: int = 90) -> dict:
    snapshots = database.get_portfolio_equity_snapshots(limit=lookback_days)
    equity_curve = compute_equity_curve()

    if not snapshots:
        return {
            "total_return": 0.0, "net_return": 0.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0,
            "equity_curve": [], "max_drawdown": 0.0, "current_drawdown": 0.0,
            "daily_returns": [], "volatility_annualized": 0.0, "sharpe": 0.0, "sortino": 0.0,
            "win_rate_by_strategy": {}, "pnl_contribution_by_strategy": {},
            "drawdown_contribution_by_strategy": {}, "exposure_by_symbol": {},
            "exposure_by_strategy": {}, "herfindahl_index": 0.0,
            "gross_exposure": 0.0, "net_exposure": 0.0, "cash": 0.0, "equity": 0.0,
            "insufficient_data": True,
        }

    equities = [float(s["equity"]) for s in snapshots]
    daily_returns = [float(s["daily_return"]) for s in snapshots]
    latest = snapshots[-1]

    starting_equity = equities[0]
    total_return = (equities[-1] - starting_equity) / starting_equity if starting_equity > 0 else 0.0

    peak = np.maximum.accumulate(equities)
    dd = (np.array(equities) - peak) / np.maximum(peak, 1e-9)
    max_drawdown = float(abs(dd.min())) if len(dd) else 0.0
    current_drawdown = float(abs(dd[-1])) if len(dd) else 0.0

    rets = np.array(daily_returns[1:]) if len(daily_returns) > 1 else np.array([])
    volatility_annualized = float(rets.std() * (252 ** 0.5)) if rets.size and rets.std() > 1e-12 else 0.0
    sharpe = float(rets.mean() / rets.std() * (252 ** 0.5)) if rets.size and rets.std() > 1e-12 else 0.0
    downside = rets[rets < 0]
    sortino = (
        float(rets.mean() / downside.std() * (252 ** 0.5))
        if downside.size and downside.std() > 1e-12 else 0.0
    )

    realized_rows = database.get_portfolio_ledger_entries(entry_type=ENTRY_REALIZED_PNL, limit=100_000)
    unrealized_rows = database.get_portfolio_ledger_entries(entry_type=ENTRY_UNREALIZED_PNL, limit=100_000)

    realized_by_strategy: dict[str, float] = defaultdict(float)
    wins_by_strategy: dict[str, int] = defaultdict(int)
    trades_by_strategy: dict[str, int] = defaultdict(int)
    for r in realized_rows:
        sid = r.get("strategy_id") or "unknown"
        amount = float(r.get("amount", 0) or 0)
        realized_by_strategy[sid] += amount
        trades_by_strategy[sid] += 1
        if amount > 0:
            wins_by_strategy[sid] += 1

    unrealized_by_strategy: dict[str, float] = defaultdict(float)
    latest_unrealized_date = max((r.get("trading_date", "") for r in unrealized_rows), default="")
    for r in unrealized_rows:
        if r.get("trading_date") == latest_unrealized_date:
            unrealized_by_strategy[r.get("strategy_id") or "unknown"] += float(r.get("amount", 0) or 0)

    pnl_contribution_by_strategy = {
        sid: realized_by_strategy.get(sid, 0.0) + unrealized_by_strategy.get(sid, 0.0)
        for sid in set(realized_by_strategy) | set(unrealized_by_strategy)
    }
    win_rate_by_strategy = {
        sid: (wins_by_strategy.get(sid, 0) / trades_by_strategy[sid]) if trades_by_strategy.get(sid) else 0.0
        for sid in trades_by_strategy
    }

    # Drawdown-contribution approximation: each strategy's PnL delta over the
    # current drawdown window (peak equity date -> now), NOT a full Brinson
    # attribution — documented limitation.
    drawdown_contribution_by_strategy: dict[str, float] = {}
    if current_drawdown > 1e-9 and len(equities) > 1:
        # `peak` is the running (monotonic non-decreasing) all-time-high; its
        # first occurrence of today's final peak value is the drawdown's start.
        peak_idx = int(np.argmax(peak == peak[-1]))
        peak_date = snapshots[peak_idx]["trading_date"]
        window_realized = [r for r in realized_rows if (r.get("trading_date") or "") >= peak_date]
        by_strategy: dict[str, float] = defaultdict(float)
        for r in window_realized:
            by_strategy[r.get("strategy_id") or "unknown"] += float(r.get("amount", 0) or 0)
        drawdown_contribution_by_strategy = dict(by_strategy)

    latest_ledger_snapshot_date = latest.get("trading_date")
    fill_rows = database.get_portfolio_ledger_entries(entry_type="FILL", limit=5000)
    exposure_by_symbol: dict[str, float] = defaultdict(float)
    exposure_by_strategy: dict[str, float] = defaultdict(float)
    net_qty: dict[tuple, float] = defaultdict(float)
    for r in fill_rows:
        sid = r.get("strategy_id") or "unknown"
        symbol = r.get("symbol") or ""
        side = (r.get("metadata") or {}).get("side")
        qty = float(r.get("quantity", 0) or 0)
        price = float(r.get("price", 0) or 0)
        signed = qty if side == "buy" else -qty
        net_qty[(sid, symbol)] += signed

    for (sid, symbol), qty in net_qty.items():
        if abs(qty) <= 1e-9:
            continue
        matching_fills = [
            r for r in fill_rows if r.get("strategy_id") == sid and r.get("symbol") == symbol
        ]
        last_price = float(matching_fills[-1].get("price", 0)) if matching_fills else 0.0
        notional = abs(qty) * last_price
        exposure_by_symbol[symbol] += notional
        exposure_by_strategy[sid] += notional

    total_exposure = sum(exposure_by_strategy.values())
    herfindahl_index = (
        sum((v / total_exposure) ** 2 for v in exposure_by_strategy.values()) if total_exposure > 0 else 0.0
    )

    return {
        "total_return": total_return,
        "net_return": total_return,
        "realized_pnl": float(latest.get("realized_pnl_cum", 0)),
        "unrealized_pnl": float(latest.get("unrealized_pnl", 0)),
        "equity_curve": equity_curve,
        "max_drawdown": max_drawdown,
        "current_drawdown": current_drawdown,
        "daily_returns": daily_returns,
        "volatility_annualized": volatility_annualized,
        "sharpe": sharpe,
        "sortino": sortino,
        "win_rate_by_strategy": win_rate_by_strategy,
        "pnl_contribution_by_strategy": pnl_contribution_by_strategy,
        "drawdown_contribution_by_strategy": drawdown_contribution_by_strategy,
        "exposure_by_symbol": dict(exposure_by_symbol),
        "exposure_by_strategy": dict(exposure_by_strategy),
        "herfindahl_index": herfindahl_index,
        "gross_exposure": float(latest.get("gross_exposure", 0)),
        "net_exposure": float(latest.get("net_exposure", 0)),
        "cash": float(latest.get("cash", 0)),
        "equity": float(latest.get("equity", 0)),
        "insufficient_data": False,
    }
