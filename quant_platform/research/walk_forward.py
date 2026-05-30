"""
Walk-forward optimisation (WFO) engine.

Prevents in-sample overfitting by repeatedly:
  1. Optimising parameters on an in-sample (IS) window.
  2. Testing the best params on the subsequent out-of-sample (OOS) window.

The final performance is the concatenated OOS equity curve — the only honest
measure of how the strategy would have performed in production.
"""

import logging
from dataclasses import dataclass
from typing import Type

import numpy as np
import pandas as pd

from ..strategies.base import BaseStrategy
from .backtester import Backtester, BacktestResult
from .metrics import Metrics, compute_metrics, validate_strategy
from .optimizer import ParameterOptimizer

logger = logging.getLogger(__name__)


@dataclass
class WindowResult:
    window_index: int
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    best_params: dict
    is_sharpe: float
    oos_sharpe: float
    oos_trades: int
    degradation: float          # oos_sharpe / is_sharpe


@dataclass
class WFOResult:
    n_windows: int
    oos_equity: pd.Series       # concatenated OOS equity — the ground truth
    oos_metrics: Metrics
    window_results: list[WindowResult]
    mean_sharpe_degradation: float
    passes_validation: bool
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "n_windows": self.n_windows,
            "oos_metrics": self.oos_metrics.to_dict(),
            "mean_sharpe_degradation": round(self.mean_sharpe_degradation, 4),
            "passes_validation": self.passes_validation,
            "notes": self.notes,
            "windows": [
                {
                    "window": w.window_index,
                    "is_period": f"{w.is_start} → {w.is_end}",
                    "oos_period": f"{w.oos_start} → {w.oos_end}",
                    "best_params": w.best_params,
                    "is_sharpe": round(w.is_sharpe, 3),
                    "oos_sharpe": round(w.oos_sharpe, 3),
                    "degradation": round(w.degradation, 3),
                }
                for w in self.window_results
            ],
        }


class WalkForwardEngine:
    def __init__(
        self,
        n_windows: int = 5,
        is_pct: float = 0.70,
        anchored: bool = False,
        n_opt_trials: int = 50,
        backtester_cfg: dict | None = None,
        validation_cfg: dict | None = None,
    ) -> None:
        self.n_windows = n_windows
        self.is_pct = is_pct
        self.anchored = anchored
        self.n_opt_trials = n_opt_trials
        self.backtester_cfg = backtester_cfg or {}
        self.validation_cfg = validation_cfg or {}

    def run(
        self,
        strategy_class: Type[BaseStrategy],
        data: dict[str, pd.DataFrame],
        base_params: dict | None = None,
    ) -> WFOResult:
        all_dates = sorted(set(d for df in data.values() for d in df.index))
        total = len(all_dates)

        if total < 100:
            raise ValueError(f"Need ≥100 bars for WFO, got {total}")

        windows = self._build_windows(all_dates)
        logger.info("WFO: %d windows over %d bars", len(windows), total)

        oos_pieces: list[pd.Series] = []
        oos_trades_all: list[dict] = []
        window_results: list[WindowResult] = []

        for idx, (is_start, is_end, oos_start, oos_end) in enumerate(windows):
            logger.info("  Window %d/%d  IS %s→%s  OOS %s→%s",
                        idx + 1, len(windows), is_start, is_end, oos_start, oos_end)

            is_data = _slice_data(data, is_start, is_end)
            oos_data = _slice_data(data, oos_start, oos_end)

            if not is_data or not oos_data:
                logger.warning("  Window %d skipped — insufficient data", idx)
                continue

            # ── Optimise on IS ────────────────────────────────────────────────
            optimizer = ParameterOptimizer(
                n_trials=self.n_opt_trials,
                backtester_cfg=self.backtester_cfg,
            )
            strategy_instance = strategy_class(**(base_params or {}))
            best_params, is_sharpe = optimizer.run(strategy_class, is_data,
                                                    strategy_instance.get_parameter_space())

            # ── Evaluate on OOS ───────────────────────────────────────────────
            bt = Backtester(**self.backtester_cfg)
            oos_strategy = strategy_class(**best_params)
            try:
                oos_result: BacktestResult = bt.run(oos_strategy, oos_data)
            except Exception as e:
                logger.error("  OOS backtest failed: %s", e)
                continue

            # Normalise OOS equity to start at 1.0 for concatenation
            oos_eq = oos_result.equity_curve / oos_result.equity_curve.iloc[0]
            oos_pieces.append(oos_eq)
            oos_trades_all.extend(oos_result.trades)

            oos_sharpe = oos_result.metrics.sharpe
            degradation = oos_sharpe / is_sharpe if is_sharpe != 0 else 0.0

            window_results.append(WindowResult(
                window_index=idx + 1,
                is_start=str(is_start), is_end=str(is_end),
                oos_start=str(oos_start), oos_end=str(oos_end),
                best_params=best_params,
                is_sharpe=is_sharpe,
                oos_sharpe=oos_sharpe,
                oos_trades=oos_result.metrics.total_trades,
                degradation=degradation,
            ))

        if not oos_pieces:
            raise RuntimeError("No OOS windows completed")

        # ── Stitch OOS equity curve (chain-linked) ────────────────────────────
        oos_combined = _chain_link(oos_pieces)
        oos_metrics = compute_metrics(oos_combined, oos_trades_all)
        mean_deg = float(np.mean([w.degradation for w in window_results]))

        # ── Validation ────────────────────────────────────────────────────────
        passes, notes = validate_strategy(oos_metrics, self.validation_cfg)
        min_deg_threshold = self.validation_cfg.get("min_oos_to_is_sharpe", 0.50)
        if mean_deg < min_deg_threshold:
            passes = False
            notes.append(
                f"Mean Sharpe degradation {mean_deg:.2f} below threshold {min_deg_threshold} "
                f"— likely overfit in-sample"
            )

        return WFOResult(
            n_windows=len(window_results),
            oos_equity=oos_combined,
            oos_metrics=oos_metrics,
            window_results=window_results,
            mean_sharpe_degradation=mean_deg,
            passes_validation=passes,
            notes=notes,
        )

    def _build_windows(self, dates: list) -> list[tuple]:
        n = len(dates)
        window_size = n // self.n_windows
        windows: list[tuple] = []

        for i in range(self.n_windows):
            if self.anchored:
                # Expanding IS: always starts at the beginning
                is_start = dates[0]
                is_end = dates[min(int(window_size * (i + 1) * self.is_pct), n - 2)]
            else:
                # Rolling: each window shifts forward
                w_start = i * window_size
                w_end = min(w_start + window_size, n - 1)
                is_start = dates[w_start]
                is_end = dates[min(w_start + int(window_size * self.is_pct), n - 2)]

            oos_start_idx = dates.index(is_end) + 1
            if self.anchored:
                oos_end_idx = min(dates.index(is_end) + window_size, n - 1)
            else:
                oos_end_idx = min(dates.index(is_end) + int(window_size * (1 - self.is_pct)), n - 1)

            if oos_start_idx >= n or oos_end_idx >= n:
                break

            windows.append((is_start, is_end, dates[oos_start_idx], dates[oos_end_idx]))

        return windows


def _slice_data(data: dict, start, end) -> dict[str, pd.DataFrame]:
    result = {}
    for sym, df in data.items():
        sliced = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        if len(sliced) >= 20:
            result[sym] = sliced
    return result


def _chain_link(pieces: list[pd.Series]) -> pd.Series:
    """Multiply normalised equity segments to produce a continuous curve."""
    segments = []
    level = 1.0
    for piece in pieces:
        scaled = piece * level
        level = float(scaled.iloc[-1])
        segments.append(scaled)
    return pd.concat(segments)
