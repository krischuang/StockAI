"""
Factor Engine — compute cross-sectional factor scores and rank the universe.

Factors
───────
  Momentum  : 12-1 month return (standard Jegadeesh-Titman)
  Value     : Earnings yield proxy (1 / forward P/E) from yfinance info
  Quality   : Return on Equity (ROE) — high quality = high ROE
  Low Vol   : Inverse 252-day realised volatility
  Growth    : 1-year revenue growth (YoY)

Each factor is:
  1. Computed per symbol.
  2. Cross-sectionally z-scored (mean=0, std=1).
  3. Ranked within universe.
  4. Combined into a composite score via configurable weights.

Usage
─────
  from quant_platform.factors.engine import FactorEngine
  engine = FactorEngine(config)
  scores = engine.score(price_data, fundamental_data)
  universe = engine.top_n(scores, n=20)
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from ..core import database

logger = logging.getLogger(__name__)

_FACTOR_WEIGHTS_DEFAULT = {
    "momentum": 0.25,
    "value": 0.20,
    "quality": 0.25,
    "low_vol": 0.15,
    "growth": 0.15,
}


@dataclass
class FactorScore:
    symbol: str
    momentum: float
    value: float
    quality: float
    low_vol: float
    growth: float
    composite: float
    rank: int


class FactorEngine:
    def __init__(self, config: dict) -> None:
        self.cfg = config.get("factors", {})
        self.weights = self.cfg.get("weights", _FACTOR_WEIGHTS_DEFAULT)
        self.universe = self.cfg.get("universe", {}).get("stocks", [])
        self.top_n_count = self.cfg.get("top_n", 20)

    # ── Public API ────────────────────────────────────────────────────────────

    def compute_and_persist(self, price_data: dict[str, pd.DataFrame],
                            date_str: str | None = None) -> list[FactorScore]:
        scores = self.score(price_data)
        date = date_str or pd.Timestamp.today().strftime("%Y-%m-%d")
        rows = [
            {
                "symbol": s.symbol, "momentum": s.momentum, "value": s.value,
                "quality": s.quality, "low_vol": s.low_vol, "growth": s.growth,
                "composite": s.composite, "rank": s.rank,
            }
            for s in scores
        ]
        database.save_factor_scores(date, rows)
        logger.info("Saved factor scores for %d symbols on %s", len(scores), date)
        return scores

    def score(self, price_data: dict[str, pd.DataFrame]) -> list[FactorScore]:
        symbols = list(price_data.keys())
        if not symbols:
            return []

        raw: dict[str, dict[str, float | None]] = {sym: {} for sym in symbols}

        # ── Momentum: 12-1 month return ───────────────────────────────────────
        for sym, df in price_data.items():
            close = df["close"] if "close" in df.columns else df.get("Close")
            if close is None or len(close) < 22:
                raw[sym]["momentum"] = None
                continue
            try:
                ret_12m = (close.iloc[-1] / close.iloc[-252]) - 1 if len(close) >= 252 else None
                ret_1m = (close.iloc[-1] / close.iloc[-22]) - 1 if len(close) >= 22 else None
                if ret_12m is not None and ret_1m is not None:
                    raw[sym]["momentum"] = float(ret_12m - ret_1m)
                else:
                    raw[sym]["momentum"] = float(ret_1m) if ret_1m is not None else None
            except Exception:
                raw[sym]["momentum"] = None

        # ── Low Volatility: inverse 252-day realised vol ──────────────────────
        for sym, df in price_data.items():
            close = df["close"] if "close" in df.columns else df.get("Close")
            if close is None or len(close) < 22:
                raw[sym]["low_vol"] = None
                continue
            try:
                daily_ret = close.pct_change().dropna()
                lookback = min(252, len(daily_ret))
                vol = float(daily_ret.iloc[-lookback:].std() * np.sqrt(252))
                raw[sym]["low_vol"] = -vol  # negative so low-vol = high score
            except Exception:
                raw[sym]["low_vol"] = None

        # ── Value, Quality, Growth: from yfinance fundamentals ────────────────
        fund = self._fetch_fundamentals(symbols)
        for sym in symbols:
            info = fund.get(sym, {})
            # Value: earnings yield = 1 / trailing P/E
            pe = info.get("trailingPE")
            raw[sym]["value"] = float(1.0 / pe) if pe and pe > 0 else None
            # Quality: return on equity
            roe = info.get("returnOnEquity")
            raw[sym]["quality"] = float(roe) if roe is not None else None
            # Growth: revenue growth
            rev_growth = info.get("revenueGrowth")
            raw[sym]["growth"] = float(rev_growth) if rev_growth is not None else None

        # ── Cross-sectional z-score each factor ───────────────────────────────
        factor_names = ["momentum", "value", "quality", "low_vol", "growth"]
        z_scores: dict[str, dict[str, float]] = {sym: {} for sym in symbols}

        for factor in factor_names:
            values = {sym: raw[sym].get(factor) for sym in symbols
                      if raw[sym].get(factor) is not None}
            if len(values) < 2:
                for sym in symbols:
                    z_scores[sym][factor] = 0.0
                continue
            arr = np.array(list(values.values()))
            mean, std = arr.mean(), arr.std()
            for sym, val in values.items():
                z_scores[sym][factor] = float((val - mean) / std) if std > 1e-9 else 0.0
            for sym in symbols:
                if sym not in values:
                    z_scores[sym][factor] = 0.0

        # ── Composite score ───────────────────────────────────────────────────
        composite = {}
        for sym in symbols:
            score = sum(
                self.weights.get(f, 0) * z_scores[sym].get(f, 0)
                for f in factor_names
            )
            composite[sym] = score

        # ── Rank (1 = best) ───────────────────────────────────────────────────
        ranked = sorted(composite, key=composite.get, reverse=True)  # type: ignore[arg-type]
        rank_map = {sym: i + 1 for i, sym in enumerate(ranked)}

        return [
            FactorScore(
                symbol=sym,
                momentum=round(z_scores[sym].get("momentum", 0), 4),
                value=round(z_scores[sym].get("value", 0), 4),
                quality=round(z_scores[sym].get("quality", 0), 4),
                low_vol=round(z_scores[sym].get("low_vol", 0), 4),
                growth=round(z_scores[sym].get("growth", 0), 4),
                composite=round(composite[sym], 4),
                rank=rank_map[sym],
            )
            for sym in symbols
        ]

    def top_n(self, scores: list[FactorScore], n: int | None = None) -> list[str]:
        n = n or self.top_n_count
        sorted_scores = sorted(scores, key=lambda s: s.rank)
        return [s.symbol for s in sorted_scores[:n]]

    # ── Fundamentals ─────────────────────────────────────────────────────────

    def _fetch_fundamentals(self, symbols: list[str]) -> dict[str, dict]:
        def _fetch_one(sym: str) -> tuple[str, dict]:
            try:
                info = yf.Ticker(sym).info
                return sym, {
                    "trailingPE": info.get("trailingPE"),
                    "returnOnEquity": info.get("returnOnEquity"),
                    "revenueGrowth": info.get("revenueGrowth"),
                    "debtToEquity": info.get("debtToEquity"),
                    "currentRatio": info.get("currentRatio"),
                }
            except Exception as e:
                logger.debug("Fundamental fetch failed for %s: %s", sym, e)
                return sym, {}

        result: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=min(len(symbols), 10)) as pool:
            futures = {pool.submit(_fetch_one, sym): sym for sym in symbols}
            for future in as_completed(futures):
                sym, data = future.result()
                result[sym] = data
        return result
