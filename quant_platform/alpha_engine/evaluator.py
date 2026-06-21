"""
Alpha formula evaluator.

Takes a Node (formula tree) and OHLCV data, returns a wide DataFrame
(dates × symbols) of cross-sectional alpha scores.

Data layout:
  input:  dict[symbol → OHLCV DataFrame]
  output: pd.DataFrame — index=dates, columns=symbols, values=alpha score
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .formula import Node

logger = logging.getLogger(__name__)


class AlphaEvaluator:
    """
    Pre-converts symbol-keyed OHLCV dicts into wide DataFrames per field,
    then evaluates formula trees efficiently with vectorised pandas ops.
    """

    def __init__(self, raw_data: dict[str, pd.DataFrame]) -> None:
        self._wide = _build_wide(raw_data)

    # ── Public API ─────────────────────────────────────────────────────────────

    def evaluate(self, node: Node) -> pd.DataFrame:
        result = self._eval(node)
        return result.astype(float)

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def _eval(self, node: Node) -> pd.DataFrame:
        if node.is_factor:
            return self._factor(node)
        return self._operator(node)

    # ── Factors ───────────────────────────────────────────────────────────────

    def _factor(self, node: Node) -> pd.DataFrame:
        w = node.window
        name = node.name
        c = self._wide.get("close", pd.DataFrame())
        v = self._wide.get("volume", pd.DataFrame())

        if name == "close":
            return c
        if name == "open":
            return self._wide.get("open", c)
        if name == "high":
            return self._wide.get("high", c)
        if name == "low":
            return self._wide.get("low", c)
        if name == "volume":
            return v
        if name == "returns":
            return c.pct_change()
        if name == "volume_change":
            return v.pct_change() if not v.empty else c.pct_change() * 0
        if name == "momentum":
            n = w or 60
            return c.pct_change(n)
        if name == "volatility":
            n = w or 20
            mp = max(5, n // 2)
            return c.pct_change().rolling(n, min_periods=mp).std()
        if name == "rsi":
            n = w or 14
            return _rsi(c, n)
        if name == "ma_dist":
            n = w or 20
            mp = max(5, n // 2)
            ma = c.rolling(n, min_periods=mp).mean()
            return c / ma.replace(0, np.nan) - 1
        if name == "atr":
            n = w or 14
            h = self._wide.get("high", c)
            lo = self._wide.get("low", c)
            tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1
                           ).max(axis=1) if not h.empty else (h - lo)
            # tr is a Series; we need per-symbol ATR
            h_w = self._wide.get("high", c)
            lo_w = self._wide.get("low", c)
            c_shift = c.shift(1)
            tr_df = pd.DataFrame({
                sym: pd.concat([
                    (h_w[sym] - lo_w[sym]).abs(),
                    (h_w[sym] - c_shift[sym]).abs(),
                    (lo_w[sym] - c_shift[sym]).abs(),
                ], axis=1).max(axis=1)
                for sym in c.columns
                if sym in h_w.columns and sym in lo_w.columns
            }, index=c.index)
            return tr_df.rolling(n, min_periods=max(3, n // 2)).mean()
        if name == "vwap_dev":
            n = w or 10
            mp = max(3, n // 2)
            typ = (self._wide.get("high", c) + self._wide.get("low", c) + c) / 3.0
            vwap = (typ * v).rolling(n, min_periods=mp).sum() / v.rolling(n, min_periods=mp).sum().replace(0, np.nan)
            return c / vwap.replace(0, np.nan) - 1
        if name == "liquidity":
            return c * v
        if name == "drawdown":
            n = w or 20
            mp = max(5, n // 2)
            rolling_max = c.rolling(n, min_periods=mp).max()
            return (c - rolling_max) / rolling_max.replace(0, np.nan)
        if name == "market_breadth":
            n = w or 50
            mp = max(5, n // 2)
            above = (c > c.rolling(n, min_periods=mp).mean()).astype(float)
            breadth = above.mean(axis=1)
            return pd.DataFrame({sym: breadth for sym in c.columns}, index=c.index)
        if name == "trend":
            n = w or 20
            return _trend_slope(c, n)
        if name == "relative_strength":
            n = w or 20
            ret_n = c.pct_change(n)
            universe_avg = ret_n.mean(axis=1)
            return ret_n.sub(universe_avg, axis=0)
        if name == "mean_reversion":
            n = w or 10
            ret_n = c.pct_change(n)
            mu = ret_n.mean(axis=1)
            sigma = ret_n.std(axis=1).clip(lower=1e-9)
            # Negative z-score: high signal = stock underperformed (mean-reverting buy)
            return -(ret_n.sub(mu, axis=0).div(sigma, axis=0))
        raise ValueError(f"Unknown factor: {name}")

    # ── Operators ─────────────────────────────────────────────────────────────

    def _operator(self, node: Node) -> pd.DataFrame:
        name = node.name
        w = node.window

        if name == "rank":
            x = self._eval(node.args[0])
            return x.rank(axis=1, pct=True)

        if name == "zscore":
            x = self._eval(node.args[0])
            mu = x.mean(axis=1)
            sigma = x.std(axis=1).clip(lower=1e-9)
            return x.sub(mu, axis=0).div(sigma, axis=0)

        if name == "neg":
            return -self._eval(node.args[0])

        if name == "abs":
            return self._eval(node.args[0]).abs()

        if name == "sign":
            return np.sign(self._eval(node.args[0]))

        if name == "ts_mean":
            x = self._eval(node.args[0])
            n = w or 20
            return x.rolling(n, min_periods=max(5, n // 2)).mean()

        if name == "ts_std":
            x = self._eval(node.args[0])
            n = w or 20
            return x.rolling(n, min_periods=max(5, n // 2)).std()

        if name == "ts_delta":
            x = self._eval(node.args[0])
            n = w or 5
            return x.diff(n)

        if name == "ts_sum":
            x = self._eval(node.args[0])
            n = w or 20
            return x.rolling(n, min_periods=max(5, n // 2)).sum()

        if name == "delay":
            x = self._eval(node.args[0])
            n = w or 5
            return x.shift(n)

        if name == "add":
            x = self._eval(node.args[0])
            y = self._eval(node.args[1])
            return x + y

        if name == "subtract":
            x = self._eval(node.args[0])
            y = self._eval(node.args[1])
            return x - y

        if name == "multiply":
            x = self._eval(node.args[0])
            y = self._eval(node.args[1])
            return x * y

        if name == "divide":
            x = self._eval(node.args[0])
            y = self._eval(node.args[1]).replace(0, np.nan)
            return x / y

        if name == "ts_max":
            x = self._eval(node.args[0])
            n = w or 20
            return x.rolling(n, min_periods=max(5, n // 2)).max()

        if name == "ts_min":
            x = self._eval(node.args[0])
            n = w or 20
            return x.rolling(n, min_periods=max(5, n // 2)).min()

        if name == "ts_corr":
            x = self._eval(node.args[0])
            y = self._eval(node.args[1])
            n = w or 20
            return _rolling_corr(x, y, n)

        if name == "decay_linear":
            x = self._eval(node.args[0])
            n = w or 10
            return _decay_linear(x, n)

        raise ValueError(f"Unknown operator: {name}")


# ── Module-level helpers ──────────────────────────────────────────────────────

def _build_wide(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Convert symbol-keyed OHLCV dict → field-keyed wide DataFrames."""
    if not raw:
        return {}
    fields = ["open", "high", "low", "close", "volume"]
    wide: dict[str, pd.DataFrame] = {}
    for field in fields:
        series = {}
        for sym, df in raw.items():
            # yfinance returns capitalized columns (Close, Open, …)
            col = next((c for c in df.columns if c.lower() == field), None)
            if col is not None:
                series[sym] = df[col]
        if series:
            wide[field] = pd.DataFrame(series)
    return wide


def _rsi(close: pd.DataFrame, period: int) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + gain / (loss + 1e-9)))


def _trend_slope(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Normalised linear regression slope over `window` days, per symbol."""
    mp = max(5, window // 2)
    t = np.arange(window, dtype=float)
    t -= t.mean()

    def _slope_series(s: pd.Series) -> pd.Series:
        def _slope(vals: np.ndarray) -> float:
            if np.any(np.isnan(vals)):
                return np.nan
            denom = float((t ** 2).sum())
            return float(np.dot(t, vals - vals.mean()) / denom) if denom > 0 else 0.0
        return s.rolling(window, min_periods=mp).apply(_slope, raw=True)

    return close.apply(_slope_series)


def _decay_linear(x: pd.DataFrame, window: int) -> pd.DataFrame:
    """Linearly decay-weighted sum: oldest weight=1, newest weight=window."""
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    mp = max(3, window // 2)
    return x.rolling(window, min_periods=mp).apply(
        lambda vals: float(np.dot(weights[-len(vals):], vals)) if len(vals) >= mp else np.nan,
        raw=True,
    )


def _rolling_corr(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    result = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    common_cols = x.columns.intersection(y.columns)
    mp = max(5, window // 2)
    for col in common_cols:
        result[col] = x[col].rolling(window, min_periods=mp).corr(y[col])
    return result
