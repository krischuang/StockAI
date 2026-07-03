"""
Rolling walk-forward validation (Phase 4.9).

Validates a strategy across multiple rolling test windows instead of relying
on one static OOS split. The strategy's rules are fixed (this platform does
not re-fit parameters per window) — "train window length" here gates how
much prior history must exist before a test window is considered valid,
matching the walk-forward convention that a window should only count if it
represents a period the strategy could plausibly have been deployed in.

Each window's TEST slice is re-simulated with the exact same event-loop
engine used by strategy discovery (signal_engine.evaluate_rules + _atr +
backtest_runner._simulate), so a walk-forward pass here means the same
signal/fill/risk logic held up out of a single static split.

A strategy should not pass profitability validation because it worked in one
lucky window — the aggregate stability metrics (pass_rate, worst_window_*,
stability_score) exist specifically to catch that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from ..execution.costs import CostConfig
from ..research.metrics import compute_metrics
from ..strategy_discovery.backtest_runner import _simulate
from ..strategy_discovery.definitions import StrategyDefinition
from ..strategy_discovery.signal_engine import _atr, evaluate_rules

DEFAULT_TRAIN_MONTHS = 24
DEFAULT_TEST_MONTHS = 6
DEFAULT_STEP_MONTHS = 3
DEFAULT_MIN_TRADES_PER_WINDOW = 20
DEFAULT_MIN_VALID_WINDOWS = 4
DEFAULT_MIN_WINDOW_SHARPE = 0.0
DEFAULT_MIN_WINDOW_RETURN = 0.0


@dataclass
class WalkForwardConfig:
    train_months: int = DEFAULT_TRAIN_MONTHS
    test_months: int = DEFAULT_TEST_MONTHS
    step_months: int = DEFAULT_STEP_MONTHS
    min_trades_per_window: int = DEFAULT_MIN_TRADES_PER_WINDOW
    min_valid_windows: int = DEFAULT_MIN_VALID_WINDOWS
    min_window_sharpe: float = DEFAULT_MIN_WINDOW_SHARPE
    min_window_return: float = DEFAULT_MIN_WINDOW_RETURN


@dataclass
class WindowResult:
    window_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    gross_return: float = 0.0
    net_return_after_costs: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    trade_count: int = 0
    passed: bool = False
    fail_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "window_index": self.window_index,
            "train_start": self.train_start, "train_end": self.train_end,
            "test_start": self.test_start, "test_end": self.test_end,
            "gross_return": round(self.gross_return, 6),
            "net_return_after_costs": round(self.net_return_after_costs, 6),
            "sharpe": round(self.sharpe, 3),
            "max_drawdown": round(self.max_drawdown, 4),
            "win_rate": round(self.win_rate, 4),
            "profit_factor": round(self.profit_factor, 3),
            "trade_count": self.trade_count,
            "passed": self.passed,
            "fail_reason": self.fail_reason,
        }


@dataclass
class WalkForwardResult:
    strategy_id: str
    windows: list[WindowResult] = field(default_factory=list)

    walk_forward_pass_rate: float = 0.0
    median_window_return: float = 0.0
    median_window_sharpe: float = 0.0
    worst_window_return: float = 0.0
    worst_window_drawdown: float = 0.0
    number_of_valid_windows: int = 0
    number_of_failed_windows: int = 0
    stability_score: float = 0.0

    insufficient_data: bool = False
    notes: list[str] = field(default_factory=list)
    evaluated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "windows": [w.to_dict() for w in self.windows],
            "walk_forward_pass_rate": round(self.walk_forward_pass_rate, 4),
            "median_window_return": round(self.median_window_return, 6),
            "median_window_sharpe": round(self.median_window_sharpe, 3),
            "worst_window_return": round(self.worst_window_return, 6),
            "worst_window_drawdown": round(self.worst_window_drawdown, 4),
            "number_of_valid_windows": self.number_of_valid_windows,
            "number_of_failed_windows": self.number_of_failed_windows,
            "stability_score": round(self.stability_score, 4),
            "insufficient_data": self.insufficient_data,
            "notes": self.notes,
            "evaluated_at": self.evaluated_at,
        }


# ── Window generation ────────────────────────────────────────────────────────

def generate_windows(
    data_start: str, data_end: str, config: WalkForwardConfig,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Returns [(train_start, train_end, test_start, test_end), ...] sliding by
    step_months, starting once train_months of history is available.
    """
    start = pd.Timestamp(data_start)
    end = pd.Timestamp(data_end)

    windows: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    train_start = start
    train_end = train_start + pd.DateOffset(months=config.train_months)
    while True:
        test_start = train_end
        test_end = test_start + pd.DateOffset(months=config.test_months)
        if test_end > end:
            break
        windows.append((train_start, train_end, test_start, test_end))
        train_start = train_start + pd.DateOffset(months=config.step_months)
        train_end = train_start + pd.DateOffset(months=config.train_months)

    return windows


# ── Per-window simulation ────────────────────────────────────────────────────

def _window_metrics(
    strategy: StrategyDefinition,
    ohlcv_by_symbol: dict[str, pd.DataFrame],
    test_start: pd.Timestamp, test_end: pd.Timestamp,
    cost_config: CostConfig,
) -> tuple[float, float, float, float, float, float, int]:
    """
    Returns (gross_return, net_return_after_costs, sharpe, max_drawdown,
    win_rate, profit_factor, trade_count) for one test window, aggregated
    across every symbol with enough bars in the window.
    """
    risk = strategy.rules.risk
    gross_daily: list[pd.Series] = []
    net_daily: list[pd.Series] = []
    all_net_trades: list[dict] = []

    for symbol, ohlcv in ohlcv_by_symbol.items():
        try:
            entry_sig = evaluate_rules(strategy.rules.entry, ohlcv)
            exit_sig = evaluate_rules(strategy.rules.exit, ohlcv)
            atr_full = _atr(ohlcv, 14)
        except Exception:
            continue

        mask = (ohlcv.index >= test_start) & (ohlcv.index < test_end)
        if mask.sum() < 20:
            continue

        try:
            gross_eq, _ = _simulate(
                ohlcv=ohlcv.loc[mask], entry_sig=entry_sig.loc[mask], exit_sig=exit_sig.loc[mask],
                atr_series=atr_full.loc[mask], stop_atr_mult=risk.stopLossATR,
                tp_atr_mult=risk.takeProfitATR, max_hold_days=risk.maxHoldDays,
                commission=0.0, slippage=0.0,
            )
            net_eq, net_trades = _simulate(
                ohlcv=ohlcv.loc[mask], entry_sig=entry_sig.loc[mask], exit_sig=exit_sig.loc[mask],
                atr_series=atr_full.loc[mask], stop_atr_mult=risk.stopLossATR,
                tp_atr_mult=risk.takeProfitATR, max_hold_days=risk.maxHoldDays,
                commission=cost_config.commission_bps / 10_000.0,
                slippage=(cost_config.spread_bps + cost_config.slippage_bps) / 10_000.0,
            )
        except Exception:
            continue

        if len(gross_eq) > 2:
            gross_daily.append(gross_eq.pct_change().dropna())
        if len(net_eq) > 2:
            net_daily.append(net_eq.pct_change().dropna())
        all_net_trades.extend(net_trades)

    trade_count = len(all_net_trades)
    if not net_daily or trade_count == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, trade_count

    gross_return = 0.0
    if gross_daily:
        gross_combined = pd.concat(gross_daily, axis=1).mean(axis=1)
        gross_return = float((1.0 + gross_combined).prod() - 1.0)

    net_combined_rets = pd.concat(net_daily, axis=1).mean(axis=1)
    net_equity = 100_000.0 * (1.0 + net_combined_rets).cumprod()
    net_equity = pd.concat([pd.Series([100_000.0], index=[net_equity.index[0] - pd.Timedelta(days=1)]), net_equity])

    trade_dicts = [
        {"pnl": t.get("pnl", 0.0), "entry_date": t.get("entry_date"), "exit_date": t.get("exit_date")}
        for t in all_net_trades
    ]
    win_rate = profit_factor = sharpe = 0.0
    max_dd = 0.0
    net_return = float(net_equity.iloc[-1] / net_equity.iloc[0] - 1.0)
    if len(net_equity) >= 2:
        m = compute_metrics(net_equity, trade_dicts)
        sharpe = m.sharpe
        max_dd = abs(m.max_drawdown)
        win_rate = m.win_rate
        profit_factor = m.profit_factor

    return gross_return, net_return, sharpe, max_dd, win_rate, profit_factor, trade_count


# ── Main entrypoint ──────────────────────────────────────────────────────────

def run_walk_forward(
    strategy_id: str,
    strategy: StrategyDefinition,
    ohlcv_by_symbol: dict[str, pd.DataFrame],
    config: WalkForwardConfig | None = None,
    cost_config: CostConfig | None = None,
) -> WalkForwardResult:
    """
    Run rolling walk-forward validation for one strategy.

    ohlcv_by_symbol must already be loaded (no network I/O here) — the
    caller (autonomous pipeline / tests) is responsible for sourcing price
    data, e.g. via strategy_discovery.backtest_runner.download_universe_data.
    """
    cfg = config or WalkForwardConfig()
    cost_cfg = cost_config or CostConfig()
    result = WalkForwardResult(strategy_id=strategy_id)

    usable = {s: df for s, df in ohlcv_by_symbol.items() if df is not None and len(df) >= 100}
    if not usable:
        result.insufficient_data = True
        result.notes.append("No usable price history for this strategy's universe.")
        return result

    data_start = min(df.index.min() for df in usable.values())
    data_end = max(df.index.max() for df in usable.values())
    windows = generate_windows(str(data_start.date()), str(data_end.date()), cfg)

    if not windows:
        result.insufficient_data = True
        result.notes.append(
            f"Not enough history for a single {cfg.train_months}mo train + "
            f"{cfg.test_months}mo test window."
        )
        return result

    for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
        gross_ret, net_ret, sharpe, max_dd, win_rate, pf, trade_count = _window_metrics(
            strategy, usable, test_start, test_end, cost_cfg,
        )

        wr = WindowResult(
            window_index=i,
            train_start=str(train_start.date()), train_end=str(train_end.date()),
            test_start=str(test_start.date()), test_end=str(test_end.date()),
            gross_return=gross_ret, net_return_after_costs=net_ret,
            sharpe=sharpe, max_drawdown=max_dd, win_rate=win_rate,
            profit_factor=pf, trade_count=trade_count,
        )

        if trade_count < cfg.min_trades_per_window:
            wr.fail_reason = f"trade_count {trade_count} < min {cfg.min_trades_per_window}"
        elif net_ret < cfg.min_window_return:
            wr.fail_reason = f"net_return {net_ret:.2%} < min {cfg.min_window_return:.2%}"
        elif sharpe < cfg.min_window_sharpe:
            wr.fail_reason = f"sharpe {sharpe:.2f} < min {cfg.min_window_sharpe}"
        else:
            wr.passed = True

        result.windows.append(wr)

    if not result.windows:
        result.insufficient_data = True
        result.notes.append("No windows evaluated.")
        return result

    valid = [w for w in result.windows if w.trade_count >= cfg.min_trades_per_window]
    passed = [w for w in result.windows if w.passed]
    failed = [w for w in valid if not w.passed]

    result.number_of_valid_windows = len(valid)
    result.number_of_failed_windows = len(failed)
    result.walk_forward_pass_rate = (len(passed) / len(valid)) if valid else 0.0

    if valid:
        returns = [w.net_return_after_costs for w in valid]
        sharpes = [w.sharpe for w in valid]
        drawdowns = [w.max_drawdown for w in valid]
        result.median_window_return = float(np.median(returns))
        result.median_window_sharpe = float(np.median(sharpes))
        result.worst_window_return = float(min(returns))
        result.worst_window_drawdown = float(max(drawdowns))

        # Stability score: rewards a high pass rate AND low dispersion in
        # returns across windows — a strategy that is consistently mediocre
        # scores higher than one that is spectacular in one window and
        # negative in the rest ("one lucky window" should not pass).
        return_std = float(np.std(returns)) if len(returns) > 1 else 0.0
        dispersion_penalty = min(1.0, return_std / (abs(result.median_window_return) + 0.02))
        result.stability_score = max(0.0, result.walk_forward_pass_rate * (1.0 - 0.5 * dispersion_penalty))

    if result.number_of_valid_windows < cfg.min_valid_windows:
        result.notes.append(
            f"Only {result.number_of_valid_windows} valid window(s) "
            f"(need >= {cfg.min_valid_windows}) — insufficient trade history for a reliable read."
        )
        result.insufficient_data = True

    return result
