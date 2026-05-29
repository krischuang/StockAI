"""
metrics.py
Computes performance statistics from the backtest results.
"""

import numpy as np
import pandas as pd
from typing import List


def compute_metrics(equity_curve: List[dict], trades: list, risk_free_rate: float = 0.0) -> dict:
    """
    Given the equity curve and trade list, return a dictionary of performance metrics.

    equity_curve: list of {date, portfolio_value} dicts (one per trading day)
    trades:       list of Trade objects
    risk_free_rate: annualized risk-free rate as a decimal (e.g. 0.04 for 4%)
    """
    df = pd.DataFrame(equity_curve)
    df["portfolio_value"] = df["portfolio_value"].astype(float)

    # --- Basic return metrics ---
    start_value = df["portfolio_value"].iloc[0]
    end_value = df["portfolio_value"].iloc[-1]
    total_return = (end_value - start_value) / start_value

    # Annualized return using CAGR formula: (end/start)^(365/days) - 1
    num_days = max((pd.to_datetime(df["date"].iloc[-1]) - pd.to_datetime(df["date"].iloc[0])).days, 1)
    annualized_return = (1 + total_return) ** (365.0 / num_days) - 1

    # --- Daily returns ---
    daily_returns = df["portfolio_value"].pct_change().dropna()

    # --- Sharpe ratio (annualized, assuming 252 trading days) ---
    daily_rf = (1 + risk_free_rate) ** (1 / 252) - 1
    excess_returns = daily_returns - daily_rf
    sharpe = (
        excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        if excess_returns.std() != 0
        else 0.0
    )

    # --- Maximum drawdown ---
    rolling_max = df["portfolio_value"].cummax()
    drawdown = (df["portfolio_value"] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # --- Trade-level metrics ---
    num_trades = len(trades)
    winning_trades = [t for t in trades if t.pnl > 0]
    win_rate = len(winning_trades) / num_trades if num_trades > 0 else 0.0

    avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0.0
    losing_trades = [t for t in trades if t.pnl <= 0]
    avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0.0

    return {
        "start_value": round(start_value, 2),
        "end_value": round(end_value, 2),
        "total_return_pct": round(total_return * 100, 4),
        "annualized_return_pct": round(annualized_return * 100, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_drawdown * 100, 4),
        "num_trades": num_trades,
        "win_rate_pct": round(win_rate * 100, 4),
        "avg_winning_trade": round(avg_win, 2),
        "avg_losing_trade": round(avg_loss, 2),
    }


def print_metrics(metrics: dict):
    """Pretty-print the metrics dictionary to the console."""
    print("\n" + "=" * 45)
    print("          BACKTEST PERFORMANCE SUMMARY")
    print("=" * 45)
    print(f"  Starting Capital : ${metrics['start_value']:>12,.2f}")
    print(f"  Ending Capital   : ${metrics['end_value']:>12,.2f}")
    print(f"  Total Return     : {metrics['total_return_pct']:>12.2f}%")
    print(f"  Annualized Return: {metrics['annualized_return_pct']:>12.2f}%")
    print(f"  Sharpe Ratio     : {metrics['sharpe_ratio']:>12.4f}")
    print(f"  Max Drawdown     : {metrics['max_drawdown_pct']:>12.2f}%")
    print("-" * 45)
    print(f"  Total Trades     : {metrics['num_trades']:>12}")
    print(f"  Win Rate         : {metrics['win_rate_pct']:>12.2f}%")
    print(f"  Avg Win  ($)     : ${metrics['avg_winning_trade']:>12,.2f}")
    print(f"  Avg Loss ($)     : ${metrics['avg_losing_trade']:>12,.2f}")
    print("=" * 45 + "\n")
