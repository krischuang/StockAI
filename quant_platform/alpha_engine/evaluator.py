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

        if name == "ts_corr":
            x = self._eval(node.args[0])
            y = self._eval(node.args[1])
            n = w or 20
            return _rolling_corr(x, y, n)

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


def _rolling_corr(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    result = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    common_cols = x.columns.intersection(y.columns)
    mp = max(5, window // 2)
    for col in common_cols:
        result[col] = x[col].rolling(window, min_periods=mp).corr(y[col])
    return result
