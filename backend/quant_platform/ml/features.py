"""
Feature engineering for ML alpha models.

All features are computed from raw OHLCV bars and are:
  • Point-in-time safe (no look-ahead)
  • Cross-sectionally normalised before model input
  • Based on empirically validated price factors
"""

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "ret_5d", "ret_20d", "ret_60d",           # momentum
    "vol_20d", "vol_60d",                      # volatility
    "rsi_14",                                  # mean-reversion
    "macd_signal",                             # trend
    "bb_position",                             # Bollinger band position
    "volume_ratio_20d",                        # volume breadth
    "price_vs_52w_high",                       # proximity to 52-week high
]


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parameters
    ----------
    df : OHLCV DataFrame with DatetimeIndex, columns: open high low close volume

    Returns
    -------
    pd.DataFrame with FEATURE_NAMES columns, same index as df
    """
    c = df["close"]
    v = df["volume"]
    out = pd.DataFrame(index=df.index)

    # ── Momentum ──────────────────────────────────────────────────────────────
    out["ret_5d"] = c.pct_change(5)
    out["ret_20d"] = c.pct_change(20)
    out["ret_60d"] = c.pct_change(60)

    # ── Volatility ────────────────────────────────────────────────────────────
    daily_ret = c.pct_change()
    out["vol_20d"] = daily_ret.rolling(20).std() * np.sqrt(252)
    out["vol_60d"] = daily_ret.rolling(60).std() * np.sqrt(252)

    # ── RSI ───────────────────────────────────────────────────────────────────
    out["rsi_14"] = _rsi(c, 14)

    # ── MACD signal line ──────────────────────────────────────────────────────
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal_line = macd.ewm(span=9, adjust=False).mean()
    out["macd_signal"] = (macd - signal_line) / (c + 1e-9)

    # ── Bollinger band position ────────────────────────────────────────────────
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    out["bb_position"] = (c - sma20) / (2 * std20 + 1e-9)

    # ── Volume ratio ──────────────────────────────────────────────────────────
    out["volume_ratio_20d"] = v / (v.rolling(20).mean() + 1e-9)

    # ── Distance from 52-week high ────────────────────────────────────────────
    high_52w = c.rolling(252).max()
    out["price_vs_52w_high"] = (c - high_52w) / (high_52w + 1e-9)

    return out[FEATURE_NAMES]


def build_dataset(
    price_data: dict[str, pd.DataFrame],
    label_forward_days: int = 5,
) -> pd.DataFrame:
    """
    Build a panel dataset for ML training.

    Returns a DataFrame with columns:
      [FEATURE_NAMES..., 'symbol', 'date', 'label', 'forward_return']

    label = 1 if forward_return > 0 else 0
    """
    pieces: list[pd.DataFrame] = []

    for sym, df in price_data.items():
        feats = compute_features(df)
        forward_ret = df["close"].pct_change(label_forward_days).shift(-label_forward_days)

        panel = feats.copy()
        panel["forward_return"] = forward_ret
        panel["label"] = (forward_ret > 0).astype(int)
        panel["symbol"] = sym
        panel["date"] = panel.index.astype(str)
        pieces.append(panel)

    if not pieces:
        return pd.DataFrame()

    combined = pd.concat(pieces).dropna()
    combined = combined.reset_index(drop=True)
    return combined


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))
