"""Unified data fetcher for US stocks (yfinance) and crypto (ccxt)."""

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to lowercase OHLCV standard and drop timezone from index."""
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "date"
    return df[["open", "high", "low", "close", "volume"]].dropna()


def fetch_stock(symbol: str, days: int = 90) -> pd.DataFrame:
    """Download OHLCV data for a US stock symbol via yfinance."""
    end = datetime.now(tz=timezone.utc)
    start = end - timedelta(days=days)
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
        if df.empty:
            logger.warning("No data returned for %s", symbol)
            return pd.DataFrame()
        return _normalize(df)
    except Exception as e:
        logger.error("Failed to fetch stock %s: %s", symbol, e)
        return pd.DataFrame()


def fetch_crypto(symbol: str, days: int = 90, exchange_id: str = "binance") -> pd.DataFrame:
    """Download OHLCV data for a crypto pair via ccxt."""
    try:
        import ccxt
    except ImportError:
        logger.error("ccxt not installed. Run: pip install ccxt")
        return pd.DataFrame()

    try:
        exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
        since_ms = int((datetime.now(tz=timezone.utc) - timedelta(days=days)).timestamp() * 1000)
        raw = exchange.fetch_ohlcv(symbol, timeframe="1d", since=since_ms, limit=days + 5)
        if not raw:
            logger.warning("No data returned for %s on %s", symbol, exchange_id)
            return pd.DataFrame()
        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("date").drop(columns=["timestamp"])
        return df.tail(days)
    except Exception as e:
        logger.error("Failed to fetch crypto %s: %s", symbol, e)
        return pd.DataFrame()


def fetch(symbol: str, days: int = 90, exchange_id: str = "binance") -> pd.DataFrame:
    """Auto-detect asset type and fetch OHLCV data."""
    if "/" in symbol:
        return fetch_crypto(symbol, days, exchange_id)
    return fetch_stock(symbol, days)


def fetch_universe(
    stocks: list[str], cryptos: list[str], days: int = 90, exchange_id: str = "binance"
) -> dict[str, pd.DataFrame]:
    """Fetch data for a full universe of symbols. Returns {symbol: df}."""
    result: dict[str, pd.DataFrame] = {}
    for sym in stocks:
        df = fetch_stock(sym, days)
        if not df.empty:
            result[sym] = df
    for sym in cryptos:
        df = fetch_crypto(sym, days, exchange_id)
        if not df.empty:
            result[sym] = df
    return result
