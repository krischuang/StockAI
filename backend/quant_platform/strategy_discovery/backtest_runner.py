"""Per-stock event-loop backtester and multi-stock aggregation for strategy discovery.

Execution model
───────────────
  • Signal evaluated on bar T-1 → entry/exit at bar T close (next-day fill).
  • ATR-based stop-loss and take-profit checked against bar T intraday High/Low.
  • Max-hold-day exit at bar T close if position age >= maxHoldDays.
  • Commission + slippage applied on every fill.
  • No look-ahead: indicators are computed on history up to and including T-1.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from ..research.metrics import compute_metrics
from .definitions import (
    DATA_END,
    DATA_START,
    PERIODS,
    PeriodResult,
    StrategyDefinition,
    UNIVERSES,
)
from .signal_engine import _atr, evaluate_rules

logger = logging.getLogger(__name__)

# Module-level price cache shared across all pipeline threads
_PRICE_CACHE: dict[str, pd.DataFrame] = {}


# ── Data download ─────────────────────────────────────────────────────────────

def download_universe_data(symbols: list[str]) -> None:
    """Download OHLCV for all symbols into _PRICE_CACHE (skips already-cached)."""
    missing = [s for s in symbols if s not in _PRICE_CACHE]
    if not missing:
        return

    logger.info("Downloading %d symbols (%s…)", len(missing), missing[0])
    try:
        if len(missing) == 1:
            raw = yf.download(
                missing[0],
                start=DATA_START, end=DATA_END,
                auto_adjust=True, progress=False,
            )
            if not raw.empty and len(raw) > 100:
                _PRICE_CACHE[missing[0]] = raw
        else:
            raw = yf.download(
                missing,
                start=DATA_START, end=DATA_END,
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=True,
            )
            if isinstance(raw.columns, pd.MultiIndex):
                for sym in missing:
                    try:
                        sym_df = raw[sym].dropna(how="all")
                        if len(sym_df) > 100:
                            _PRICE_CACHE[sym] = sym_df
                    except (KeyError, Exception):
                        pass
    except Exception as exc:
        logger.warning("Download failed: %s", exc)


# ── Single-stock simulation ───────────────────────────────────────────────────

def _simulate(
    ohlcv: pd.DataFrame,
    entry_sig: pd.Series,
    exit_sig: pd.Series,
    atr_series: pd.Series,
    stop_atr_mult: float,
    tp_atr_mult: float,
    max_hold_days: int,
    commission: float = 0.001,
    slippage: float = 0.0005,
    starting_capital: float = 100_000.0,
) -> tuple[pd.Series, list[dict]]:
    """
    Event-loop simulation.  Returns (equity_curve, trades).
    Entry/exit fill at next bar's close.
    """
    equity     = starting_capital
    position   = False
    shares     = 0.0
    entry_price = 0.0
    stop_price  = 0.0
    tp_price    = 0.0
    entry_date  = None
    hold_days   = 0
    entry_equity = starting_capital

    eq_pts: dict = {}
    trades: list[dict] = []

    closes = ohlcv["Close"]
    highs  = ohlcv["High"]
    lows   = ohlcv["Low"]
    idx    = ohlcv.index

    for i in range(1, len(ohlcv)):
        date  = idx[i]
        close = closes.iloc[i]
        high  = highs.iloc[i]
        low   = lows.iloc[i]

        if pd.isna(close) or close <= 0:
            eq_pts[date] = equity
            continue

        if not position:
            if entry_sig.iloc[i - 1]:
                fill = close * (1.0 + slippage + commission)
                if fill <= 0:
                    eq_pts[date] = equity
                    continue
                shares = equity / fill
                entry_price  = fill
                entry_equity = equity
                atr_val = float(atr_series.iloc[i - 1]) if not pd.isna(atr_series.iloc[i - 1]) else close * 0.02
                if atr_val <= 0:
                    atr_val = close * 0.02
                stop_price = entry_price - stop_atr_mult * atr_val
                tp_price   = entry_price + tp_atr_mult   * atr_val
                entry_date = date
                hold_days  = 0
                position   = True

        else:
            hold_days += 1
            exit_fill   = None
            exit_reason = None

            if low <= stop_price:
                exit_fill   = max(stop_price, low) * (1.0 - slippage - commission)
                exit_reason = "stop_loss"
            elif high >= tp_price:
                exit_fill   = min(tp_price, high) * (1.0 - slippage - commission)
                exit_reason = "take_profit"
            elif exit_sig.iloc[i - 1] or hold_days >= max_hold_days:
                exit_fill   = close * (1.0 - slippage - commission)
                exit_reason = "signal" if exit_sig.iloc[i - 1] else "max_hold"

            if exit_fill is not None and exit_fill > 0:
                proceeds = shares * exit_fill
                pnl      = proceeds - entry_equity
                equity   = proceeds
                trades.append({
                    "entry_date":  str(entry_date.date()) if hasattr(entry_date, "date") else str(entry_date),
                    "exit_date":   str(date.date())       if hasattr(date, "date")       else str(date),
                    "entry_price": round(float(entry_price), 4),
                    "exit_price":  round(float(exit_fill),   4),
                    "pnl":         round(float(pnl),         2),
                    "pnl_pct":     round(float(proceeds / entry_equity - 1), 6),
                    "hold_days":   hold_days,
                    "exit_reason": exit_reason,
                })
                position = False

        if position:
            eq_pts[date] = shares * close
        else:
            eq_pts[date] = equity

    eq = pd.Series(eq_pts)
    return eq[eq > 0], trades


# ── Per-stock, all-periods runner ─────────────────────────────────────────────

def run_strategy_on_stock(
    symbol: str,
    ohlcv: pd.DataFrame,
    strategy: StrategyDefinition,
) -> dict[str, tuple[pd.Series, list[dict]]]:
    """
    Run strategy on one stock across all three periods.
    Returns {period: (equity_curve, trades)}.
    """
    risk = strategy.rules.risk
    results: dict[str, tuple[pd.Series, list[dict]]] = {}

    try:
        entry_sig = evaluate_rules(strategy.rules.entry, ohlcv)
        exit_sig  = evaluate_rules(strategy.rules.exit,  ohlcv)
        atr_full  = _atr(ohlcv, 14)
    except Exception as exc:
        logger.debug("Signal error %s / %s: %s", symbol, strategy.name, exc)
        return results

    for period, (start, end) in PERIODS.items():
        mask = (ohlcv.index >= start) & (ohlcv.index <= end)
        if mask.sum() < 50:
            continue
        try:
            eq, trades = _simulate(
                ohlcv        = ohlcv.loc[mask],
                entry_sig    = entry_sig.loc[mask],
                exit_sig     = exit_sig.loc[mask],
                atr_series   = atr_full.loc[mask],
                stop_atr_mult = risk.stopLossATR,
                tp_atr_mult   = risk.takeProfitATR,
                max_hold_days = risk.maxHoldDays,
            )
            results[period] = (eq, trades)
        except Exception as exc:
            logger.debug("Sim error %s / %s / %s: %s", period, symbol, strategy.name, exc)

    return results


# ── Aggregation across stocks ─────────────────────────────────────────────────

def _period_result(
    equity: pd.Series, trades: list[dict], period: str
) -> PeriodResult:
    start, end = PERIODS[period]
    if len(equity) < 5 or not trades:
        return PeriodResult(period=period, start=start, end=end)
    m = compute_metrics(equity, trades)
    return PeriodResult(
        period        = period,
        start         = start,
        end           = end,
        total_return  = m.total_return,
        cagr          = m.cagr,
        sharpe        = m.sharpe,
        max_drawdown  = m.max_drawdown,
        num_trades    = m.total_trades,
        win_rate      = m.win_rate,
        profit_factor = m.profit_factor,
    )


def aggregate_across_stocks(
    stock_results: dict[str, dict[str, tuple[pd.Series, list[dict]]]],
) -> tuple[dict[str, PeriodResult], pd.Series, list[dict], float, list[str]]:
    """
    Merge per-stock results into combined period metrics.

    Returns
    -------
    (period_results, full_equity, all_trades, recent_3m_return, passing_stocks)
    """
    period_equities: dict[str, list[pd.Series]] = {p: [] for p in PERIODS}
    period_trades:   dict[str, list[dict]]       = {p: [] for p in PERIODS}
    stocks_active: set[str] = set()

    for symbol, per_period in stock_results.items():
        for period, (eq, trades) in per_period.items():
            if trades:
                period_equities[period].append(eq)
                period_trades[period].extend(trades)
                stocks_active.add(symbol)

    # Per-period combined results
    period_results: dict[str, PeriodResult] = {}
    for period in PERIODS:
        eqs    = period_equities[period]
        trades = period_trades[period]
        if not eqs:
            start, end = PERIODS[period]
            period_results[period] = PeriodResult(period=period, start=start, end=end)
            continue

        # Average daily returns across stocks
        daily_rets = pd.concat(
            [eq.pct_change() for eq in eqs], axis=1
        ).mean(axis=1).dropna()
        combined_eq = 100_000.0 * (1.0 + daily_rets).cumprod()

        pr = _period_result(combined_eq, trades, period)
        pr.symbols_with_trades = len(eqs)
        period_results[period] = pr

    # Full equity (all periods chained, averaged across stocks)
    all_daily: list[pd.Series] = []
    for per_period in stock_results.values():
        stock_chunks = []
        for period in ("train", "validation", "oos"):
            if period in per_period and per_period[period][1]:
                stock_chunks.append(per_period[period][0])
        if stock_chunks:
            combined = pd.concat(stock_chunks).sort_index()
            daily_r  = combined.pct_change().dropna()
            if len(daily_r) > 5:
                all_daily.append(daily_r)

    if all_daily:
        avg_ret    = pd.concat(all_daily, axis=1).mean(axis=1)
        full_equity = 100_000.0 * (1.0 + avg_ret).cumprod()
        full_equity = full_equity.dropna()
    else:
        full_equity = pd.Series(dtype=float)

    all_trades = []
    for p in ("train", "validation", "oos"):
        all_trades.extend(period_trades.get(p, []))

    # Recent 3-month return from OOS period
    recent_3m = 0.0
    oos_eqs = period_equities.get("oos", [])
    if oos_eqs:
        oos_ret = pd.concat([e.pct_change().dropna() for e in oos_eqs], axis=1).mean(axis=1)
        if len(oos_ret) >= 63:
            recent_3m = float((1.0 + oos_ret.iloc[-63:]).prod() - 1.0)
        elif len(oos_ret) > 0:
            recent_3m = float((1.0 + oos_ret).prod() - 1.0)

    return period_results, full_equity, all_trades, recent_3m, sorted(stocks_active)
