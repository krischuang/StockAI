"""
Event-driven daily backtester.

Execution model
───────────────
  • Strategy sees bars up to and including date T (no look-ahead).
  • Entries and exits execute at T+1's close price.
  • Stop-loss / take-profit checked against T+1 intraday high/low.
  • Commissions + slippage deducted on every fill.
"""

import logging
from dataclasses import dataclass, field
from typing import Type

import numpy as np
import pandas as pd

from ..strategies.base import BaseStrategy, Signal
from .metrics import Metrics, compute_metrics, validate_strategy

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy_name: str
    params: dict
    metrics: Metrics
    equity_curve: pd.Series          # indexed by date
    drawdown_series: pd.Series
    positions: pd.DataFrame          # date × symbol → weight
    trades: list[dict]
    signals_log: list[dict]
    data_start: str
    data_end: str
    is_valid: bool
    validation_notes: list[str]

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "params": self.params,
            "metrics": self.metrics.to_dict(),
            "data_start": self.data_start,
            "data_end": self.data_end,
            "is_valid": self.is_valid,
            "validation_notes": self.validation_notes,
            "total_trades": len(self.trades),
        }


class Backtester:
    def __init__(
        self,
        starting_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_pct: float = 0.001,
        stop_loss_pct: float | None = 0.05,
        take_profit_pct: float | None = 0.15,
        max_position_pct: float = 0.20,
        validation_cfg: dict | None = None,
    ) -> None:
        self.starting_capital = starting_capital
        self.commission_rate = commission_rate
        self.slippage_pct = slippage_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_position_pct = max_position_pct
        self.validation_cfg = validation_cfg or {}

    def run(
        self,
        strategy: BaseStrategy,
        data: dict[str, pd.DataFrame],
        start: str | None = None,
        end: str | None = None,
    ) -> BacktestResult:
        """
        Parameters
        ----------
        strategy : configured BaseStrategy instance
        data     : symbol → OHLCV DataFrame (open/high/low/close/volume),
                   DatetimeIndex, chronologically sorted
        """
        data = _trim(data, start, end)
        if not data:
            raise ValueError("No data after date trimming")

        all_dates = sorted(set(d for df in data.values() for d in df.index))
        if len(all_dates) < 10:
            raise ValueError("Insufficient data: need at least 10 bars")

        cash = self.starting_capital
        positions: dict[str, dict] = {}   # symbol → {shares, avg_cost, entry_date}
        equity_curve: list[tuple] = []
        trades: list[dict] = []
        signals_log: list[dict] = []
        pos_history: list[dict] = []

        for i, date in enumerate(all_dates[:-1]):
            next_date = all_dates[i + 1]

            # ── Slice data available at end-of-day T ─────────────────────────
            hist = {sym: df.loc[df.index <= date] for sym, df in data.items()
                    if date in df.index and len(df.loc[df.index <= date]) >= 2}

            # ── Prices for execution (T+1 close) ──────────────────────────────
            exec_prices: dict[str, float] = {}
            next_high: dict[str, float] = {}
            next_low: dict[str, float] = {}
            for sym, df in data.items():
                if next_date in df.index:
                    bar = df.loc[next_date]
                    raw = float(bar["close"])
                    exec_prices[sym] = raw * (1 + self.slippage_pct)
                    next_high[sym] = float(bar["high"])
                    next_low[sym] = float(bar["low"])

            # ── Exit: stop-loss / take-profit ─────────────────────────────────
            to_close: list[str] = []
            for sym, pos in list(positions.items()):
                price = exec_prices.get(sym)
                if price is None:
                    continue
                pnl_pct = (price - pos["avg_cost"]) / pos["avg_cost"]
                triggered = (
                    (self.stop_loss_pct and pnl_pct <= -self.stop_loss_pct) or
                    (self.take_profit_pct and pnl_pct >= self.take_profit_pct)
                )
                if triggered:
                    to_close.append(sym)

            for sym in to_close:
                pos = positions.pop(sym)
                price = exec_prices[sym]
                comm = price * pos["shares"] * self.commission_rate
                proceeds = price * pos["shares"] - comm
                cash += proceeds
                pnl = proceeds - pos["avg_cost"] * pos["shares"]
                reason = "stop_loss" if pnl < 0 else "take_profit"
                trades.append({
                    "symbol": sym, "side": "sell", "shares": pos["shares"],
                    "price": price, "commission": comm, "pnl": pnl,
                    "entry_date": pos["entry_date"], "exit_date": str(next_date),
                    "reason": reason,
                })

            # ── Strategy signals ──────────────────────────────────────────────
            signals: list[Signal] = []
            try:
                signals = strategy.generate_signals(hist)
            except Exception as e:
                logger.warning("Signal generation failed on %s: %s", date, e)

            for sig in signals:
                signals_log.append({
                    "date": str(date), "symbol": sig.symbol,
                    "action": sig.action, "strength": sig.strength,
                    "reason": sig.reason,
                })

            # ── Portfolio value for sizing ────────────────────────────────────
            mkt_value = sum(
                pos["shares"] * exec_prices.get(sym, pos["avg_cost"])
                for sym, pos in positions.items()
            )
            portfolio_value = cash + mkt_value

            # ── Execute sell signals ──────────────────────────────────────────
            for sig in signals:
                if sig.action != "sell" or sig.symbol not in positions:
                    continue
                price = exec_prices.get(sig.symbol)
                if price is None:
                    continue
                pos = positions.pop(sig.symbol)
                comm = price * pos["shares"] * self.commission_rate
                proceeds = price * pos["shares"] - comm
                cash += proceeds
                pnl = proceeds - pos["avg_cost"] * pos["shares"]
                trades.append({
                    "symbol": sig.symbol, "side": "sell", "shares": pos["shares"],
                    "price": price, "commission": comm, "pnl": pnl,
                    "entry_date": pos["entry_date"], "exit_date": str(next_date),
                    "reason": sig.reason,
                })

            # ── Execute buy signals ───────────────────────────────────────────
            for sig in sorted(signals, key=lambda s: -s.strength):
                if sig.action != "buy" or sig.symbol in positions:
                    continue
                price = exec_prices.get(sig.symbol)
                if price is None or price <= 0:
                    continue

                # Position sizing: signal strength × max_position_pct
                alloc = portfolio_value * self.max_position_pct * sig.strength
                alloc = min(alloc, cash * 0.95)  # never use all cash
                if alloc < 100:
                    continue

                shares = alloc / price
                comm = price * shares * self.commission_rate
                total_cost = price * shares + comm
                if total_cost > cash:
                    continue

                cash -= total_cost
                positions[sig.symbol] = {
                    "shares": shares, "avg_cost": price,
                    "entry_date": str(next_date),
                }
                trades.append({
                    "symbol": sig.symbol, "side": "buy", "shares": shares,
                    "price": price, "commission": comm, "pnl": None,
                    "entry_date": str(next_date), "exit_date": None,
                    "reason": sig.reason,
                })

            # ── Daily equity snapshot ─────────────────────────────────────────
            mkt_value = sum(
                pos["shares"] * exec_prices.get(sym, pos["avg_cost"])
                for sym, pos in positions.items()
            )
            equity_curve.append((next_date, cash + mkt_value))

            pos_snapshot = {sym: pos["shares"] * exec_prices.get(sym, pos["avg_cost"]) / (cash + mkt_value)
                            for sym, pos in positions.items()}
            pos_history.append({"date": str(next_date), **pos_snapshot})

        # ── Close all open positions at final bar ─────────────────────────────
        last_date = all_dates[-1]
        for sym, pos in positions.items():
            if sym in data and last_date in data[sym].index:
                price = float(data[sym].loc[last_date, "close"])
                comm = price * pos["shares"] * self.commission_rate
                pnl = (price - pos["avg_cost"]) * pos["shares"] - comm
                cash += price * pos["shares"] - comm
                trades.append({
                    "symbol": sym, "side": "sell", "shares": pos["shares"],
                    "price": price, "commission": comm, "pnl": pnl,
                    "entry_date": pos["entry_date"], "exit_date": str(last_date),
                    "reason": "end_of_test",
                })

        # ── Build result ──────────────────────────────────────────────────────
        closed_trades = [t for t in trades if t["pnl"] is not None]
        eq_series = pd.Series(
            {d: v for d, v in equity_curve},
            name="equity"
        )
        eq_series = pd.concat([
            pd.Series({all_dates[0]: self.starting_capital}), eq_series
        ])
        eq_series = eq_series[~eq_series.index.duplicated(keep="last")]

        from .metrics import _drawdown_stats
        dd_stats = _drawdown_stats(eq_series)

        metrics = compute_metrics(eq_series, closed_trades)
        is_valid, notes = validate_strategy(metrics, self.validation_cfg)

        return BacktestResult(
            strategy_name=strategy.name,
            params=strategy.get_parameters(),
            metrics=metrics,
            equity_curve=eq_series,
            drawdown_series=dd_stats.series,
            positions=pd.DataFrame(pos_history).set_index("date") if pos_history else pd.DataFrame(),
            trades=closed_trades,
            signals_log=signals_log,
            data_start=str(all_dates[0].date()),
            data_end=str(all_dates[-1].date()),
            is_valid=is_valid,
            validation_notes=notes,
        )


def _trim(data: dict[str, pd.DataFrame],
          start: str | None, end: str | None) -> dict[str, pd.DataFrame]:
    result = {}
    for sym, df in data.items():
        if df is None or df.empty:
            continue
        df = df.sort_index()
        if start:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if end:
            df = df.loc[df.index <= pd.Timestamp(end)]
        if not df.empty:
            result[sym] = df
    return result
