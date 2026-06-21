"""
Cross-sectional alpha backtester.

Given an alpha score matrix (dates × symbols) and a returns matrix, builds a
long-only equal-weight portfolio of the top N ranked stocks, rebalanced at a
fixed frequency, then computes comprehensive performance metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_TRADING_DAYS = 252
_RISK_FREE = 0.05


@dataclass
class BacktestResult:
    equity_curve: list[float]
    dates: list[str]
    metrics: dict
    yearly_returns: dict[str, float]
    monthly_returns: dict[str, float]  # "YYYY-MM" → return
    is_metrics: dict   # in-sample (first 70%)
    oos_metrics: dict  # out-of-sample (last 30%)
    top_holdings: list[dict]  # last rebalance holdings


def backtest_alpha(
    alpha_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    top_n: int = 10,
    rebalance_freq: str = "W",
    is_split: float = 0.70,
) -> BacktestResult:
    """
    Parameters
    ----------
    alpha_df      : dates × symbols, alpha scores (higher = better)
    returns_df    : dates × symbols, daily simple returns
    top_n         : number of positions held
    rebalance_freq: 'D' | 'W' | 'M'
    is_split      : fraction of period used as in-sample
    """
    # Align on common dates and symbols
    common_dates = alpha_df.index.intersection(returns_df.index)
    common_syms = alpha_df.columns.intersection(returns_df.columns)
    if len(common_dates) < 20 or len(common_syms) < top_n:
        raise ValueError(f"Insufficient data: {len(common_dates)} dates, {len(common_syms)} symbols")

    alpha = alpha_df.loc[common_dates, common_syms]
    rets = returns_df.loc[common_dates, common_syms]

    # Drop rows where alpha is fully NaN (pre-warmup)
    alpha = alpha.dropna(how="all")
    common_dates = alpha.index.intersection(rets.index)
    alpha = alpha.loc[common_dates]
    rets = rets.loc[common_dates]

    if len(common_dates) < 20:
        raise ValueError("After dropping NaN rows, fewer than 20 dates remain")

    # ── Rebalance schedule ─────────────────────────────────────────────────
    if rebalance_freq == "W":
        freq_str = "W-FRI"
    elif rebalance_freq == "M":
        freq_str = "ME"
    else:
        freq_str = "D"

    if rebalance_freq == "D":
        rebal_set = set(common_dates)
    else:
        rebal_idx = alpha.resample(freq_str).last().index
        rebal_set = set(rebal_idx)

    # ── Portfolio simulation ───────────────────────────────────────────────
    port_returns: list[float] = []
    weights: dict[str, float] = {}
    turnover_list: list[float] = []
    last_holdings: list[str] = []

    for dt in common_dates:
        # Rebalance?
        if dt in rebal_set:
            alpha_row = alpha.loc[dt].dropna()
            valid = alpha_row[np.isfinite(alpha_row)]
            if len(valid) >= max(top_n, 5):
                top_syms = valid.nlargest(top_n).index.tolist()
                new_w = {s: 1.0 / len(top_syms) for s in top_syms}

                # Two-way turnover
                all_syms = set(weights) | set(new_w)
                to = sum(abs(new_w.get(s, 0) - weights.get(s, 0)) for s in all_syms) / 2
                turnover_list.append(float(to))

                weights = new_w
                last_holdings = top_syms

        # Daily return
        if weights:
            day_ret = sum(
                w * float(rets.at[dt, sym])
                for sym, w in weights.items()
                if sym in rets.columns and not np.isnan(rets.at[dt, sym])
            )
            port_returns.append(day_ret)
        else:
            port_returns.append(0.0)

    port_ret_series = pd.Series(port_returns, index=common_dates)

    # ── Equity curve ───────────────────────────────────────────────────────
    equity = (1 + port_ret_series).cumprod()

    # ── Full-period metrics ────────────────────────────────────────────────
    full_metrics = _compute_metrics(port_ret_series, turnover_list)

    # ── IS / OOS split ─────────────────────────────────────────────────────
    split_idx = max(1, int(len(common_dates) * is_split))
    is_rets = port_ret_series.iloc[:split_idx]
    oos_rets = port_ret_series.iloc[split_idx:]
    is_metrics = _compute_metrics(is_rets, turnover_list[:split_idx])
    oos_metrics = _compute_metrics(oos_rets, [])

    # ── Year-by-year returns ────────────────────────────────────────────────
    yearly = (
        port_ret_series
        .groupby(port_ret_series.index.year)
        .apply(lambda r: round(float((1 + r).prod() - 1) * 100, 2))
    )
    yearly_returns = {str(y): v for y, v in yearly.items()}

    # ── Monthly returns ────────────────────────────────────────────────────
    monthly = port_ret_series.resample("ME").apply(
        lambda r: round(float((1 + r).prod() - 1) * 100, 2)
    )
    monthly_returns = {str(dt)[:7]: v for dt, v in monthly.items()}

    # ── Top holdings (last rebalance) ──────────────────────────────────────
    top_holdings = [
        {"symbol": sym, "weight": round(1.0 / len(last_holdings), 4)}
        for sym in last_holdings
    ]

    return BacktestResult(
        equity_curve=equity.tolist(),
        dates=[str(d)[:10] for d in equity.index],
        metrics=full_metrics,
        yearly_returns=yearly_returns,
        monthly_returns=monthly_returns,
        is_metrics=is_metrics,
        oos_metrics=oos_metrics,
        top_holdings=top_holdings,
    )


def _compute_metrics(returns: pd.Series, turnover_list: list[float]) -> dict:
    if len(returns) < 5:
        return {"error": "Insufficient data", "sharpe_ratio": 0.0, "cagr": 0.0, "max_drawdown_pct": -100.0}

    annual_factor = _TRADING_DAYS / len(returns)
    total_return = float((1 + returns).prod() - 1)
    cagr = (1 + total_return) ** annual_factor - 1

    annual_vol = float(returns.std()) * np.sqrt(_TRADING_DAYS)
    sharpe = float((cagr - _RISK_FREE) / annual_vol) if annual_vol > 1e-9 else 0.0

    downside = returns[returns < 0]
    sortino_vol = float(downside.std()) * np.sqrt(_TRADING_DAYS) if len(downside) > 2 else annual_vol
    sortino = float((cagr - _RISK_FREE) / sortino_vol) if sortino_vol > 1e-9 else 0.0

    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd = float(drawdown.min())
    max_dd_pct = round(max_dd * 100, 2)

    win_rate = float((returns > 0).mean())

    # Year-by-year: fraction of calendar years with positive returns
    yearly = returns.groupby(returns.index.year).apply(lambda r: float((1 + r).prod() - 1))
    stability = float((yearly > 0).mean()) if len(yearly) >= 2 else 0.5

    avg_turnover = float(np.mean(turnover_list)) if turnover_list else 0.0
    n_rebalances = len(turnover_list)
    annual_turnover = avg_turnover * (52 if n_rebalances > 0 else 0)

    # Calmar ratio: annualised return / absolute max drawdown
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    # Profit factor: sum of gains / sum of losses (>1 = profitable)
    gains = float(returns[returns > 0].sum())
    losses = float(abs(returns[returns < 0].sum()))
    profit_factor = gains / losses if losses > 1e-9 else (10.0 if gains > 0 else 0.0)

    # Recovery factor: total return / absolute max drawdown
    recovery_factor = float(total_return / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    return {
        "cagr": round(cagr * 100, 2),
        "total_return": round(total_return * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "profit_factor": round(profit_factor, 3),
        "recovery_factor": round(recovery_factor, 3),
        "max_drawdown_pct": max_dd_pct,
        "win_rate": round(win_rate, 4),
        "annual_volatility": round(annual_vol * 100, 2),
        "avg_turnover": round(avg_turnover, 4),
        "annual_turnover": round(annual_turnover, 2),
        "stability_score": round(stability, 3),
        "n_rebalances": n_rebalances,
        "n_days": len(returns),
    }
