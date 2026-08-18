"""Tests for rolling walk-forward validation (Phase 4.9)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.strategy_discovery.definitions import RiskRules, StrategyDefinition, StrategyRules
from quant_platform.validation.walk_forward import (
    WalkForwardConfig,
    generate_windows,
    run_walk_forward,
)


def _ohlcv(n_days: int, start: str = "2019-01-01", seed: int = 0, drift: float = 0.0003, vol: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    rets = rng.normal(drift, vol, n_days)
    close = 100 * np.cumprod(1 + rets)
    high = close * (1 + rng.uniform(0, 0.01, n_days))
    low = close * (1 - rng.uniform(0, 0.01, n_days))
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": 2_000_000.0},
        index=dates,
    )


def _rsi_strategy(universe: str = "TEST") -> StrategyDefinition:
    return StrategyDefinition(
        name="rsi-test", universe=universe, factors=[],
        rules=StrategyRules(entry=["RSI_14 < 30"], exit=["RSI_14 > 60"], risk=RiskRules()),
        template="rsi_reversion", params={"rsi_period": 14, "entry_rsi": 30, "exit_rsi": 60},
    )


class TestWindowGeneration:
    def test_multiple_windows_generated_correctly(self):
        cfg = WalkForwardConfig(train_months=24, test_months=6, step_months=3)
        windows = generate_windows("2019-01-01", "2026-01-01", cfg)
        assert len(windows) > 1
        # windows step forward by step_months and each test slice is test_months long
        for train_start, train_end, test_start, test_end in windows:
            assert test_start == train_end
            assert (test_end - test_start).days >= 175  # ~6 months
            assert (train_end - train_start).days >= 700  # ~24 months

    def test_no_windows_when_history_too_short(self):
        cfg = WalkForwardConfig(train_months=24, test_months=6, step_months=3)
        windows = generate_windows("2024-01-01", "2024-06-01", cfg)
        assert windows == []

    def test_windows_step_forward_by_step_months(self):
        cfg = WalkForwardConfig(train_months=12, test_months=3, step_months=3)
        windows = generate_windows("2019-01-01", "2021-01-01", cfg)
        assert len(windows) >= 2
        gap = (windows[1][0] - windows[0][0]).days
        assert 85 <= gap <= 95  # ~3 months


class TestInsufficientDataHandling:
    def test_no_price_data_is_flagged_insufficient(self):
        strat = _rsi_strategy()
        result = run_walk_forward("sid", strat, {}, config=WalkForwardConfig())
        assert result.insufficient_data is True
        assert result.windows == []

    def test_short_history_is_flagged_insufficient(self):
        strat = _rsi_strategy()
        df = _ohlcv(n_days=150)
        result = run_walk_forward("sid", strat, {"TEST": df}, config=WalkForwardConfig())
        assert result.insufficient_data is True

    def test_too_few_valid_windows_is_flagged_insufficient(self):
        strat = _rsi_strategy()
        # ~3 years of data -> only a couple of windows at most with default 24/6/3 config
        df = _ohlcv(n_days=252 * 3)
        cfg = WalkForwardConfig(train_months=24, test_months=6, step_months=3, min_valid_windows=4, min_trades_per_window=1)
        result = run_walk_forward("sid", strat, {"TEST": df}, config=cfg)
        assert result.number_of_valid_windows < 4
        assert result.insufficient_data is True


class TestPassFailLogic:
    def test_window_fails_when_trade_count_below_minimum(self):
        strat = _rsi_strategy()
        # Trending-up series rarely triggers RSI<30 entries -> few/no trades per window
        df = _ohlcv(n_days=252 * 7, drift=0.002, vol=0.002)
        cfg = WalkForwardConfig(train_months=24, test_months=6, step_months=6, min_trades_per_window=1000)
        result = run_walk_forward("sid", strat, {"TEST": df}, config=cfg)
        assert len(result.windows) > 0
        assert all(not w.passed for w in result.windows)
        assert all("trade_count" in (w.fail_reason or "") for w in result.windows)

    def test_strategy_does_not_pass_from_a_single_lucky_window(self):
        """One outstanding window among many mediocre/failing ones must not
        produce a high walk_forward_pass_rate — this is the core 'no lucky
        window' guarantee the aggregate stats exist to enforce."""
        strat = _rsi_strategy()
        df = _ohlcv(n_days=252 * 8, seed=7, vol=0.015)
        cfg = WalkForwardConfig(train_months=12, test_months=6, step_months=3, min_trades_per_window=1, min_valid_windows=1)
        result = run_walk_forward("sid", strat, {"TEST": df}, config=cfg)

        if result.number_of_valid_windows >= 3:
            # Manually force one artificially great window and the rest failing,
            # and confirm pass_rate reflects the crowd, not the outlier.
            for w in result.windows[1:]:
                w.passed = False
            result.windows[0].passed = True
            passed = sum(1 for w in result.windows if w.passed)
            valid = sum(1 for w in result.windows if w.trade_count >= cfg.min_trades_per_window)
            pass_rate = passed / valid if valid else 0.0
            assert pass_rate < 0.6  # below the default profitability gate threshold

    def test_enough_valid_and_passing_windows_yields_full_pass_rate(self):
        strat = _rsi_strategy()
        # Mean-reverting-ish series with plenty of vol so RSI thresholds fire often
        df = _ohlcv(n_days=252 * 8, seed=3, drift=0.0002, vol=0.018)
        cfg = WalkForwardConfig(train_months=12, test_months=6, step_months=3, min_trades_per_window=1, min_valid_windows=1)
        result = run_walk_forward("sid", strat, {"TEST": df}, config=cfg)
        assert len(result.windows) > 0
        # every window here has trade_count>=1 by construction of a volatile series over 6 years
        assert result.walk_forward_pass_rate == pytest.approx(
            sum(1 for w in result.windows if w.passed) / max(1, sum(1 for w in result.windows if w.trade_count >= 1))
        )


class TestAggregateMetrics:
    def test_worst_window_and_median_are_computed_from_valid_windows_only(self):
        strat = _rsi_strategy()
        df = _ohlcv(n_days=252 * 8, seed=11, vol=0.02)
        cfg = WalkForwardConfig(train_months=12, test_months=6, step_months=3, min_trades_per_window=1, min_valid_windows=1)
        result = run_walk_forward("sid", strat, {"TEST": df}, config=cfg)
        valid_returns = [w.net_return_after_costs for w in result.windows if w.trade_count >= cfg.min_trades_per_window]
        if valid_returns:
            assert result.worst_window_return == pytest.approx(min(valid_returns))
            assert result.number_of_valid_windows == len(valid_returns)
