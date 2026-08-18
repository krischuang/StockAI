"""Institutional-grade performance metrics for strategy evaluation."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

TRADING_DAYS = 252
_RF_DAILY = 0.05 / TRADING_DAYS   # 5% annual risk-free rate


@dataclass
class Metrics:
    # Return metrics
    cagr: float
    total_return: float
    annualised_volatility: float

    # Risk-adjusted
    sharpe: float
    sortino: float
    calmar: float

    # Drawdown
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration: int    # trading days

    # Trade statistics
    total_trades: int
    win_rate: float
    profit_factor: float
    expectancy: float             # average dollar gain per trade
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    avg_trade_duration: float     # trading days

    def to_dict(self) -> dict:
        return {
            "cagr": self.cagr,
            "total_return": self.total_return,
            "annualised_volatility": self.annualised_volatility,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "avg_drawdown": self.avg_drawdown,
            "max_drawdown_duration": self.max_drawdown_duration,
            "total_trades": self.total_trades,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "expectancy": self.expectancy,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "largest_win": self.largest_win,
            "largest_loss": self.largest_loss,
            "avg_trade_duration": self.avg_trade_duration,
        }

    def summary_line(self) -> str:
        return (
            f"CAGR {self.cagr*100:+.1f}%  Sharpe {self.sharpe:.2f}  "
            f"Sortino {self.sortino:.2f}  Calmar {self.calmar:.2f}  "
            f"MaxDD {self.max_drawdown*100:.1f}%  "
            f"WinRate {self.win_rate*100:.0f}%  PF {self.profit_factor:.2f}  "
            f"Trades {self.total_trades}"
        )


class DrawdownStats(NamedTuple):
    series: pd.Series      # drawdown at each date
    max_dd: float
    avg_dd: float
    max_duration: int      # calendar days in worst DD


def compute_metrics(equity: pd.Series, trades: list[dict],
                    rf_daily: float = _RF_DAILY) -> Metrics:
    """
    Parameters
    ----------
    equity  : pd.Series indexed by date, values = portfolio NAV
    trades  : list of dicts with keys: pnl, entry_date, exit_date
    """
    if len(equity) < 2:
        return _empty_metrics()

    daily_ret = equity.pct_change().dropna()
    n_days = len(equity)

    # ── Return metrics ────────────────────────────────────────────────────────
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    years = n_days / TRADING_DAYS
    cagr = (1 + total_return) ** (1 / max(years, 1e-6)) - 1
    ann_vol = daily_ret.std() * np.sqrt(TRADING_DAYS)

    # ── Sharpe ────────────────────────────────────────────────────────────────
    excess = daily_ret - rf_daily
    sharpe = float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS)) if excess.std() > 0 else 0.0

    # ── Sortino ───────────────────────────────────────────────────────────────
    downside = daily_ret[daily_ret < rf_daily] - rf_daily
    dd_std = float(np.sqrt((downside**2).mean()) * np.sqrt(TRADING_DAYS)) if len(downside) > 0 else 1e-9
    sortino = float((daily_ret.mean() - rf_daily) * TRADING_DAYS / dd_std)

    # ── Drawdown ──────────────────────────────────────────────────────────────
    dd_stats = _drawdown_stats(equity)
    calmar = float(cagr / abs(dd_stats.max_dd)) if dd_stats.max_dd < 0 else 0.0

    # ── Trade statistics ──────────────────────────────────────────────────────
    if trades:
        pnls = [t.get("pnl", 0.0) for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        win_rate = len(wins) / len(pnls)
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses)) or 1e-10
        profit_factor = gross_profit / gross_loss

        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

        # Trade duration in trading days
        durations = []
        for t in trades:
            if t.get("entry_date") and t.get("exit_date"):
                try:
                    d = (pd.Timestamp(t["exit_date"]) - pd.Timestamp(t["entry_date"])).days
                    durations.append(d)
                except Exception:
                    pass
        avg_duration = float(np.mean(durations)) if durations else 0.0
    else:
        win_rate = profit_factor = expectancy = 0.0
        avg_win = avg_loss = avg_duration = 0.0
        pnls = []

    return Metrics(
        cagr=round(float(cagr), 6),
        total_return=round(float(total_return), 6),
        annualised_volatility=round(float(ann_vol), 6),
        sharpe=round(sharpe, 4),
        sortino=round(sortino, 4),
        calmar=round(calmar, 4),
        max_drawdown=round(float(dd_stats.max_dd), 6),
        avg_drawdown=round(float(dd_stats.avg_dd), 6),
        max_drawdown_duration=dd_stats.max_duration,
        total_trades=len(trades),
        win_rate=round(float(win_rate), 4),
        profit_factor=round(float(profit_factor), 4),
        expectancy=round(float(expectancy), 4),
        avg_win=round(float(avg_win), 4),
        avg_loss=round(float(avg_loss), 4),
        largest_win=round(float(max(pnls, default=0.0)), 4),
        largest_loss=round(float(min(pnls, default=0.0)), 4),
        avg_trade_duration=round(float(avg_duration), 2),
    )


def _drawdown_stats(equity: pd.Series) -> DrawdownStats:
    peak = equity.cummax()
    dd = (equity - peak) / peak

    max_dd = float(dd.min())
    avg_dd = float(dd[dd < 0].mean()) if (dd < 0).any() else 0.0

    # Longest drawdown duration
    in_dd = dd < 0
    max_dur = 0
    cur = 0
    for v in in_dd:
        cur = cur + 1 if v else 0
        max_dur = max(max_dur, cur)

    return DrawdownStats(series=dd, max_dd=max_dd, avg_dd=avg_dd, max_duration=max_dur)


def validate_strategy(metrics: Metrics, cfg: dict) -> tuple[bool, list[str]]:
    """
    Apply institutional validation rules. Returns (passes, list_of_notes).
    """
    notes: list[str] = []
    passes = True

    checks = [
        (metrics.sharpe < cfg.get("min_sharpe", 0.5),
         f"Sharpe {metrics.sharpe:.2f} below min {cfg.get('min_sharpe', 0.5)}"),
        (metrics.max_drawdown < -cfg.get("max_drawdown", 0.30),
         f"Max drawdown {metrics.max_drawdown*100:.1f}% exceeds limit"),
        (metrics.total_trades < cfg.get("min_trades", 30),
         f"Only {metrics.total_trades} trades — insufficient sample"),
        (metrics.profit_factor < cfg.get("min_profit_factor", 1.20),
         f"Profit factor {metrics.profit_factor:.2f} below min {cfg.get('min_profit_factor', 1.2)}"),
        (metrics.cagr <= 0,
         "Negative CAGR — strategy destroys value"),
    ]

    for failed, msg in checks:
        if failed:
            notes.append(msg)
            passes = False

    if passes:
        notes.append("All validation checks passed")

    return passes, notes


def _empty_metrics() -> Metrics:
    return Metrics(
        cagr=0.0, total_return=0.0, annualised_volatility=0.0,
        sharpe=0.0, sortino=0.0, calmar=0.0,
        max_drawdown=0.0, avg_drawdown=0.0, max_drawdown_duration=0,
        total_trades=0, win_rate=0.0, profit_factor=0.0, expectancy=0.0,
        avg_win=0.0, avg_loss=0.0, largest_win=0.0, largest_loss=0.0,
        avg_trade_duration=0.0,
    )
