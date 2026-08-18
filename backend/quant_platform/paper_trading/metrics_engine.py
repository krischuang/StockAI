"""Session metrics and degradation detection for paper trading."""
from __future__ import annotations

import numpy as np

from ..core import database

_RF_DAILY = 0.05 / 252


def compute_session_metrics(
    session_id:     str,
    current_equity: float,
    initial_cash:   float,
) -> dict:
    """
    Compute forward paper-trading performance metrics from stored history.
    Also updates the drawdown column on the latest equity-curve point.
    """
    eq_curve = database.get_paper_equity_curve(session_id)
    trades   = database.get_paper_trades(session_id)

    m: dict = {
        "total_return":    (current_equity - initial_cash) / initial_cash if initial_cash else 0.0,
        "max_drawdown":    0.0,
        "sharpe":          0.0,
        "win_rate":        0.0,
        "profit_factor":   0.0,
        "total_trades":    len(trades),
        "avg_trade_return": 0.0,
        "avg_holding_days": 0.0,
        "realized_pnl":    0.0,
        "current_equity":  current_equity,
    }

    # Max drawdown from equity curve
    if len(eq_curve) >= 2:
        equities  = np.array([float(e["equity"]) for e in eq_curve])
        peak      = np.maximum.accumulate(equities)
        dds       = (equities - peak) / np.where(peak > 0, peak, 1.0)
        m["max_drawdown"] = float(np.min(dds))
        # Patch last equity-curve point's drawdown in DB
        if eq_curve:
            database.update_paper_equity_drawdown(eq_curve[-1]["id"], float(dds[-1]))

    # Sharpe from daily equity returns
    if len(eq_curve) >= 10:
        equities    = np.array([float(e["equity"]) for e in eq_curve])
        daily_rets  = np.diff(equities) / np.where(equities[:-1] > 0, equities[:-1], 1.0)
        excess      = daily_rets - _RF_DAILY
        std         = excess.std()
        m["sharpe"] = float((excess.mean() / std) * np.sqrt(252)) if std > 0 else 0.0

    # Trade metrics
    if trades:
        net_pnls  = [float(t.get("net_pnl",      0)) for t in trades]
        ret_pcts  = [float(t.get("return_pct",    0)) for t in trades]
        hold_days = [float(t.get("holding_days",  0)) for t in trades]
        winners   = [p for p in net_pnls if p > 0]
        losers    = [p for p in net_pnls if p <= 0]
        gross_win = sum(winners)
        gross_loss = abs(sum(losers))

        m["win_rate"]         = len(winners) / len(trades)
        m["avg_trade_return"] = float(np.mean(ret_pcts))
        m["avg_holding_days"] = float(np.mean(hold_days))
        m["realized_pnl"]     = sum(net_pnls)
        m["profit_factor"]    = (
            min(gross_win / gross_loss, 99.9) if gross_loss > 0
            else (99.9 if gross_win > 0 else 0.0)
        )

    return m


def compute_degradation(metrics: dict, candidate: dict) -> str:
    """
    Compare forward paper metrics against original backtest metrics.

    Rules
    -----
    DEGRADED  : paper Sharpe < 0 AND backtest Sharpe > 1
    DEGRADED  : paper drawdown > 1.5× backtest max drawdown
    WATCH     : paper return < 0 after ≥ 10 trades
    OK        : otherwise
    """
    paper_sharpe  = float(metrics.get("sharpe",       0.0))
    paper_dd      = abs(float(metrics.get("max_drawdown", 0.0)))
    paper_return  = float(metrics.get("total_return",  0.0))
    total_trades  = int(  metrics.get("total_trades",  0))

    bt_sharpe = float(candidate.get("sharpe")       or 0.0)
    bt_dd     = abs(float(candidate.get("max_drawdown") or 0.0))

    if paper_sharpe < 0 and bt_sharpe > 1.0:
        return "DEGRADED"
    if bt_dd > 0 and paper_dd > 1.5 * bt_dd:
        return "DEGRADED"
    if total_trades >= 10 and paper_return < 0:
        return "WATCH"
    return "OK"
