"""Technical indicator computation and rule evaluation for strategy discovery.

Supported indicator names
─────────────────────────
  Close              — closing price
  Volume             — trading volume
  RSI_N              — RSI with period N
  SMA_N              — N-period simple MA of Close
  EMA_N              — N-period EMA of Close
  MOM_N              — N-period momentum  (pct_change(N))
  ATR_N              — N-period Average True Range
  ATR_SMA_N          — N-period SMA of ATR(14)
  ATR_N_SMA_M        — M-period SMA of ATR(N)
  High_N             — N-period rolling max of High  (shifted 1 bar to avoid look-ahead)
  Low_N              — N-period rolling min of Low   (shifted 1 bar)
  Volume_SMA_N       — N-period SMA of Volume
  PCTDIST_N          — (Close − SMA_N) / SMA_N  (signed deviation from MA)

Supported rule operators
────────────────────────
  >  <  >=  <=
  crossabove  — lhs crosses above rhs (both sides may be indicators)
  crossbelow  — lhs crosses below  rhs
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Low-level indicator helpers ───────────────────────────────────────────────

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta    = close.diff()
    gain     = delta.clip(lower=0.0)
    loss     = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0.0, 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(ohlcv: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c  = ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
    prev_c   = c.shift(1)
    tr = pd.concat(
        [h - l, (h - prev_c).abs(), (l - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


# ── Indicator dispatcher ───────────────────────────────────────────────────────

def parse_indicator(name: str, data: pd.DataFrame) -> pd.Series:
    """Return a pd.Series for the named indicator computed on OHLCV data."""

    if name == "Close":
        return data["Close"]
    if name == "Volume":
        return data["Volume"]

    if name.startswith("RSI_"):
        return _rsi(data["Close"], int(name[4:]))

    if name.startswith("SMA_"):
        return data["Close"].rolling(int(name[4:])).mean()

    if name.startswith("EMA_"):
        return data["Close"].ewm(span=int(name[4:]), min_periods=int(name[4:])).mean()

    if name.startswith("MOM_"):
        return data["Close"].pct_change(int(name[4:]))

    # ATR_SMA_N  → N-period SMA of ATR(14)
    if name.startswith("ATR_SMA_"):
        sma_n = int(name[8:])
        return _atr(data, 14).rolling(sma_n).mean()

    # ATR_N_SMA_M  → M-period SMA of ATR(N)
    # ATR_N        → ATR with period N
    if name.startswith("ATR_"):
        rest = name[4:]
        if "_SMA_" in rest:
            atr_part, sma_part = rest.split("_SMA_", 1)
            return _atr(data, int(atr_part)).rolling(int(sma_part)).mean()
        return _atr(data, int(rest))

    if name.startswith("High_"):
        period = int(name[5:])
        return data["High"].rolling(period).max().shift(1)

    if name.startswith("Low_"):
        period = int(name[4:])
        return data["Low"].rolling(period).min().shift(1)

    if name.startswith("Volume_SMA_"):
        return data["Volume"].rolling(int(name[11:])).mean()

    if name.startswith("PCTDIST_"):
        period = int(name[8:])
        sma = data["Close"].rolling(period).mean()
        return (data["Close"] - sma) / sma.replace(0.0, 1e-10)

    raise ValueError(f"Unknown indicator: {name!r}")


# ── Rule parser ────────────────────────────────────────────────────────────────

def parse_rule(rule: str, data: pd.DataFrame) -> pd.Series:
    """
    Parse a rule string and return a boolean pd.Series.

    Format: 'LHS OP RHS'
    LHS/RHS may be indicator names or numeric literals.
    """
    parts = rule.strip().split()
    if len(parts) != 3:
        raise ValueError(f"Rule must have exactly 3 space-separated tokens: {rule!r}")

    lhs_name, op, rhs_name = parts
    lhs = parse_indicator(lhs_name, data)

    try:
        rhs_val = float(rhs_name)
        rhs = pd.Series(rhs_val, index=lhs.index)
    except ValueError:
        rhs = parse_indicator(rhs_name, data)

    if op == ">":
        return (lhs > rhs).fillna(False)
    if op == "<":
        return (lhs < rhs).fillna(False)
    if op == ">=":
        return (lhs >= rhs).fillna(False)
    if op == "<=":
        return (lhs <= rhs).fillna(False)
    if op == "crossabove":
        return ((lhs > rhs) & (lhs.shift(1) <= rhs.shift(1))).fillna(False)
    if op == "crossbelow":
        return ((lhs < rhs) & (lhs.shift(1) >= rhs.shift(1))).fillna(False)

    raise ValueError(f"Unknown operator: {op!r}")


def evaluate_rules(rules: list[str], data: pd.DataFrame) -> pd.Series:
    """AND-combination of all rules → boolean signal series."""
    if not rules:
        return pd.Series(False, index=data.index)

    result = parse_rule(rules[0], data)
    for r in rules[1:]:
        result = result & parse_rule(r, data)
    return result.fillna(False)
