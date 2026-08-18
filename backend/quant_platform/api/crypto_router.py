"""
Crypto analysis API routes.

  GET  /api/crypto/coins               — list of supported coins
  GET  /api/crypto/chart               — OHLCV + indicators for one coin
  GET  /api/crypto/stats               — quick stats for multiple coins
  POST /api/crypto/compare             — correlation + performance comparison
"""

import logging
import math

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

crypto_router = APIRouter(prefix="/api/crypto", tags=["crypto"])

# ── Supported coins ───────────────────────────────────────────────────────────

COINS: dict[str, str] = {
    "BTC/USDT":   "Bitcoin",
    "ETH/USDT":   "Ethereum",
    "BNB/USDT":   "BNB",
    "SOL/USDT":   "Solana",
    "XRP/USDT":   "Ripple",
    "ADA/USDT":   "Cardano",
    "AVAX/USDT":  "Avalanche",
    "DOGE/USDT":  "Dogecoin",
    "TRX/USDT":   "TRON",
    "DOT/USDT":   "Polkadot",
    "MATIC/USDT": "Polygon",
    "LTC/USDT":   "Litecoin",
    "LINK/USDT":  "Chainlink",
    "UNI/USDT":   "Uniswap",
    "ATOM/USDT":  "Cosmos",
    "NEAR/USDT":  "NEAR Protocol",
    "APT/USDT":   "Aptos",
    "ARB/USDT":   "Arbitrum",
    "OP/USDT":    "Optimism",
    "INJ/USDT":   "Injective",
}

DEFAULT_EXCHANGE = "binance"


# ── Indicator helpers ─────────────────────────────────────────────────────────

def _sma(series: pd.Series, w: int) -> pd.Series:
    return series.rolling(w).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + gain / (loss + 1e-9)))


def _macd(series: pd.Series, fast: int = 12, slow: int = 26,
          signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = _ema(series, fast)
    ema_slow = _ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bollinger(series: pd.Series, window: int = 20,
               n_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = _sma(series, window)
    std = series.rolling(window).std()
    return mid + n_std * std, mid, mid - n_std * std


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, lo, c = df["high"], df["low"], df["close"]
    tr = pd.concat([
        h - lo,
        (h - c.shift(1)).abs(),
        (lo - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _safe(v: object) -> float | None:
    try:
        f = float(v)  # type: ignore[arg-type]
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    except (TypeError, ValueError):
        return None


# ── Data fetching ─────────────────────────────────────────────────────────────

def _fetch(symbol: str, days: int = 180,
           exchange: str = DEFAULT_EXCHANGE) -> pd.DataFrame:
    from live_trader.data.fetcher import fetch_crypto
    df = fetch_crypto(symbol, days=days, exchange_id=exchange)
    if df.empty:
        raise HTTPException(status_code=404,
                            detail=f"No data for {symbol} on {exchange}")
    return df


def _pct_change(df: pd.DataFrame, periods: int) -> float | None:
    if len(df) <= periods:
        return None
    s = float(df["close"].iloc[-periods - 1])
    e = float(df["close"].iloc[-1])
    return round((e / s - 1.0) * 100, 2) if s > 0 else None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@crypto_router.get("/coins")
def list_coins():
    return {"coins": [{"symbol": s, "name": n} for s, n in COINS.items()]}


@crypto_router.get("/chart")
def get_chart(
    symbol: str = Query("BTC/USDT"),
    days: int = Query(180, ge=7, le=730),
    exchange: str = Query(DEFAULT_EXCHANGE),
):
    """Return OHLCV candles + all technical indicators for one coin."""
    df = _fetch(symbol, days=days, exchange=exchange)
    close = df["close"]

    # Moving averages
    sma20  = _sma(close, 20)
    sma50  = _sma(close, 50)
    sma200 = _sma(close, 200)
    ema9   = _ema(close, 9)
    ema21  = _ema(close, 21)

    # Oscillators
    rsi14              = _rsi(close, 14)
    macd_l, macd_s, macd_h = _macd(close)

    # Volatility
    bb_up, bb_mid, bb_lo = _bollinger(close)
    atr14               = _atr(df)

    # Volume MA
    vol_sma20 = _sma(df["volume"], 20)

    # Trend: % of MAs price is above (0-4)
    trend_score = sum([
        (close > sma20).astype(int),
        (close > sma50).astype(int),
        (close > sma200).astype(int),
        (close > ema21).astype(int),
    ]).iloc[-1]

    candles = []
    for i in range(len(df)):
        row = df.iloc[i]
        date_str = str(df.index[i])[:10]
        candles.append({
            "date":        date_str,
            "open":        _safe(row["open"]),
            "high":        _safe(row["high"]),
            "low":         _safe(row["low"]),
            "close":       _safe(row["close"]),
            "volume":      _safe(row["volume"]),
            "sma20":       _safe(sma20.iloc[i]),
            "sma50":       _safe(sma50.iloc[i]),
            "sma200":      _safe(sma200.iloc[i]),
            "ema9":        _safe(ema9.iloc[i]),
            "ema21":       _safe(ema21.iloc[i]),
            "bb_upper":    _safe(bb_up.iloc[i]),
            "bb_mid":      _safe(bb_mid.iloc[i]),
            "bb_lower":    _safe(bb_lo.iloc[i]),
            "rsi":         _safe(rsi14.iloc[i]),
            "macd":        _safe(macd_l.iloc[i]),
            "macd_signal": _safe(macd_s.iloc[i]),
            "macd_hist":   _safe(macd_h.iloc[i]),
            "atr":         _safe(atr14.iloc[i]),
            "vol_sma20":   _safe(vol_sma20.iloc[i]),
        })

    current = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(df) > 1 else current
    vol_30d = float(close.pct_change().tail(30).std() * np.sqrt(365) * 100)

    return {
        "symbol":       symbol,
        "name":         COINS.get(symbol, symbol),
        "exchange":     exchange,
        "current_price": round(current, 4),
        "change_24h_pct": round((current / prev_close - 1) * 100, 2),
        "change_7d_pct":  _pct_change(df, 7),
        "change_30d_pct": _pct_change(df, 30),
        "change_90d_pct": _pct_change(df, 90),
        "vol_30d_annualised_pct": round(vol_30d, 1),
        "rsi_current":  _safe(rsi14.iloc[-1]),
        "trend_score":  int(trend_score),   # 0–4 MAs above price
        "atr_pct":      round(float(atr14.iloc[-1]) / current * 100, 2) if current > 0 else None,
        "candles":      candles,
    }


@crypto_router.get("/stats")
def get_stats(
    symbols: str = Query("BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT"),
    days: int = Query(90, ge=7, le=365),
    exchange: str = Query(DEFAULT_EXCHANGE),
):
    """Quick stats for a comma-separated list of coin symbols."""
    sym_list = [s.strip() for s in symbols.split(",") if s.strip()]
    results = []
    for sym in sym_list:
        try:
            df = _fetch(sym, days=days, exchange=exchange)
            close = df["close"]
            current = float(close.iloc[-1])
            rsi = _rsi(close, 14)
            results.append({
                "symbol":            sym,
                "name":              COINS.get(sym, sym),
                "price":             round(current, 4),
                "change_24h_pct":    _pct_change(df, 1),
                "change_7d_pct":     _pct_change(df, 7),
                "change_30d_pct":    _pct_change(df, 30),
                "rsi":               _safe(rsi.iloc[-1]),
                "vol_pct":           round(
                    float(close.pct_change().tail(30).std()) * np.sqrt(365) * 100, 1
                ),
                "above_sma200":      bool(current > float(_sma(close, 200).iloc[-1]))
                                     if len(df) >= 200 else None,
            })
        except Exception as e:
            logger.warning("Stats failed for %s: %s", sym, e)
            results.append({"symbol": sym, "name": COINS.get(sym, sym), "error": str(e)})
    return {"stats": results}


class CompareRequest(BaseModel):
    symbols: list[str] = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]
    days: int = 90
    exchange: str = DEFAULT_EXCHANGE


@crypto_router.post("/compare")
def compare_coins(req: CompareRequest):
    """Return normalised performance + correlation matrix for multiple coins."""
    series: dict[str, pd.Series] = {}
    for sym in req.symbols[:10]:
        try:
            df = _fetch(sym, days=req.days, exchange=req.exchange)
            series[sym] = df["close"].rename(sym)
        except Exception as e:
            logger.warning("Compare: skipped %s — %s", sym, e)

    if not series:
        raise HTTPException(status_code=404, detail="No data for any symbol")

    prices = pd.concat(series.values(), axis=1).dropna(how="all").ffill(limit=3)
    returns = prices.pct_change().dropna()

    # Normalised to 100 at start
    normed = (prices / prices.iloc[0] * 100).round(2)

    # Correlation matrix
    corr = returns.corr().round(3)

    perf = []
    for sym in prices.columns:
        close = prices[sym].dropna()
        if close.empty:
            continue
        start, end = float(close.iloc[0]), float(close.iloc[-1])
        total_ret = (end / start - 1) * 100 if start > 0 else 0.0
        vol = float(returns[sym].dropna().std() * np.sqrt(365) * 100)
        sharpe = (float(returns[sym].dropna().mean()) * 365 /
                  max(float(returns[sym].dropna().std()) * np.sqrt(365), 1e-9))
        rsi_val = _rsi(close, 14)
        perf.append({
            "symbol":       sym,
            "name":         COINS.get(sym, sym),
            "start_price":  round(start, 4),
            "end_price":    round(end, 4),
            "total_return_pct": round(total_ret, 2),
            "volatility_pct":   round(vol, 1),
            "sharpe":           round(sharpe, 2),
            "rsi":              _safe(rsi_val.iloc[-1]),
        })

    normed_records = [
        {"date": str(dt)[:10], **{sym: _safe(normed[sym].iloc[i])
                                  for sym in normed.columns}}
        for i, dt in enumerate(normed.index)
    ]

    corr_dict: dict[str, dict[str, float | None]] = {}
    for s1 in corr.index:
        corr_dict[s1] = {s2: _safe(corr.loc[s1, s2]) for s2 in corr.columns}

    return {
        "symbols":       list(prices.columns),
        "days":          req.days,
        "performance":   perf,
        "normalised":    normed_records[-200:],   # cap to 200 pts for payload size
        "correlations":  corr_dict,
    }
