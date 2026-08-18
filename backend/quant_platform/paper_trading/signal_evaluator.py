"""Forward signal evaluator for paper trading.

Reuses Phase 3 signal_engine to evaluate entry/exit rules on the latest
available market bar.  No future data is used — signals are always computed
on the last fully-closed trading day.
"""
from __future__ import annotations

import json
import logging
from datetime import timedelta

import pandas as pd
import yfinance as yf

from ..core.timeutils import now_syd, parse_syd
from ..strategy_discovery.signal_engine import _atr, evaluate_rules
from ..strategy_discovery.definitions import UNIVERSES

logger = logging.getLogger(__name__)

# Module-level cache: symbol → (DataFrame, fetch_date_str)
_OHLCV_CACHE: dict[str, tuple[pd.DataFrame, str]] = {}
_TODAY = ""  # reset daily


def _fetch(symbol: str, lookback_days: int = 500) -> pd.DataFrame | None:
    """Download OHLCV for *symbol* and cache it for the current calendar day."""
    global _TODAY
    today = now_syd().strftime("%Y-%m-%d")

    if symbol in _OHLCV_CACHE:
        df, cached_date = _OHLCV_CACHE[symbol]
        if cached_date == today:
            return df

    start = (now_syd() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    try:
        raw = yf.download(symbol, start=start, progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            logger.warning(
                "yfinance: symbol=%s start=%s interval=1d rows=0 — empty response "
                "(non-US symbols may need a suffix, e.g. 'BHP.AX' for ASX)",
                symbol, start,
            )
            return None
        # Flatten MultiIndex if present
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        n_rows = len(raw)
        if n_rows < 30:
            logger.warning(
                "yfinance: symbol=%s start=%s interval=1d rows=%d — need ≥ 30 rows",
                symbol, start, n_rows,
            )
            return None
        _OHLCV_CACHE[symbol] = (raw, today)
        return raw
    except Exception as exc:
        logger.warning(
            "yfinance: symbol=%s start=%s interval=1d rows=0 error=%s",
            symbol, start, exc,
        )
        return None


def evaluate_signals(
    candidate: dict,
    open_positions: list[dict],
) -> tuple[list[dict], dict[str, float], str | None, list[str]]:
    """
    Evaluate entry/exit signals for all symbols in the candidate's universe.

    Returns
    -------
    signals        : list of signal dicts (BUY or SELL)
    current_prices : symbol → latest close price (for unrealised PnL update)
    sim_date       : last available trading date string (YYYY-MM-DD), or None
    fetch_failures : symbols for which market data could not be downloaded
    """
    rules_raw = candidate.get("rules") or {}
    if isinstance(rules_raw, str):
        import json as _json
        rules_raw = _json.loads(rules_raw)

    entry_rules: list[str] = rules_raw.get("entry", [])
    exit_rules:  list[str] = rules_raw.get("exit",  [])
    risk:        dict       = rules_raw.get("risk",  {})

    stop_atr_mult = float(risk.get("stopLossATR",   2.0))
    tp_atr_mult   = float(risk.get("takeProfitATR", 3.0))
    max_hold_days = int(  risk.get("maxHoldDays",   20))

    universe = candidate.get("universe", "")
    symbols  = UNIVERSES.get(universe, [])
    if not symbols:
        # Scanner-sourced dynamic universes (e.g. "SCANNER_TOP*") only exist as an
        # in-memory symbol map during strategy discovery (pipeline.py) and are never
        # registered in the static UNIVERSES dict, so they can't be resolved here by
        # name. Fall back to the concrete symbol list captured on the candidate at
        # discovery time.
        passing_stocks = candidate.get("passing_stocks") or []
        if isinstance(passing_stocks, str):
            passing_stocks = json.loads(passing_stocks) if passing_stocks else []
        symbols = passing_stocks

    pos_by_symbol: dict[str, dict] = {
        p["symbol"]: p for p in open_positions if p["status"] == "OPEN"
    }

    signals:        list[dict]       = []
    current_prices: dict[str, float] = {}
    sim_date: str | None             = None
    fetch_failures: list[str]        = []

    for sym in symbols:
        ohlcv = _fetch(sym)
        if ohlcv is None or len(ohlcv) < 30:
            fetch_failures.append(sym)
            continue

        bar_date  = ohlcv.index[-1].strftime("%Y-%m-%d")
        sim_date  = sim_date or bar_date  # take first valid date as sim_date

        close_now = float(ohlcv["Close"].iloc[-1])
        high_now  = float(ohlcv["High"].iloc[-1])
        low_now   = float(ohlcv["Low"].iloc[-1])
        atr_now   = float(_atr(ohlcv).iloc[-1]) if len(ohlcv) >= 15 else 0.0

        current_prices[sym] = close_now
        pos = pos_by_symbol.get(sym)

        # ── Exit evaluation (position open) ───────────────────────────────────
        if pos:
            exit_triggered = False
            exit_reason    = ""

            stop_price = pos.get("stop_price")
            if stop_price is not None and low_now <= float(stop_price):
                exit_triggered = True
                exit_reason = f"Stop loss: low {low_now:.2f} ≤ stop {float(stop_price):.2f}"

            tp_price = pos.get("take_profit_price")
            if not exit_triggered and tp_price is not None and high_now >= float(tp_price):
                exit_triggered = True
                exit_reason = f"Take profit: high {high_now:.2f} ≥ TP {float(tp_price):.2f}"

            if not exit_triggered and pos.get("opened_at"):
                try:
                    opened   = parse_syd(pos["opened_at"][:10])
                    held     = (now_syd() - opened).days
                    max_hold = int(pos.get("max_hold_days") or max_hold_days)
                    if held >= max_hold:
                        exit_triggered = True
                        exit_reason = f"Max hold {max_hold}d reached (held {held}d)"
                except Exception:
                    pass

            if not exit_triggered and exit_rules:
                try:
                    if bool(evaluate_rules(exit_rules, ohlcv).iloc[-1]):
                        exit_triggered = True
                        exit_reason = "; ".join(exit_rules)
                except Exception as exc:
                    logger.warning("[%s] exit rule error: %s", sym, exc)

            if exit_triggered:
                signals.append({
                    "symbol":          sym,
                    "signal_date":     bar_date,
                    "signal_type":     "SELL",
                    "signal_strength": 1.0,
                    "reason":          exit_reason,
                    "raw_indicators":  {"close": close_now, "atr": atr_now},
                    "fill_price_hint": close_now,
                })

        # ── Entry evaluation (no open position) ───────────────────────────────
        elif entry_rules:
            try:
                if bool(evaluate_rules(entry_rules, ohlcv).iloc[-1]):
                    signals.append({
                        "symbol":            sym,
                        "signal_date":       bar_date,
                        "signal_type":       "BUY",
                        "signal_strength":   1.0,
                        "reason":            "; ".join(entry_rules),
                        "raw_indicators":    {"close": close_now, "atr": atr_now},
                        "fill_price_hint":   close_now,
                        "stop_price":        close_now - stop_atr_mult * atr_now if atr_now else None,
                        "take_profit_price": close_now + tp_atr_mult  * atr_now if atr_now else None,
                        "max_hold_days":     max_hold_days,
                    })
            except Exception as exc:
                logger.warning("[%s] entry rule error: %s", sym, exc)

    if sim_date is None and fetch_failures:
        logger.warning(
            "[evaluate_signals] all %d symbol(s) failed to fetch market data: %s",
            len(fetch_failures), ", ".join(fetch_failures[:10]),
        )

    return signals, current_prices, sim_date, fetch_failures
