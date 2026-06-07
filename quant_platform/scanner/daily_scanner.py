"""
DailyScanner: multi-factor ranking of a universe of assets.

Scoring factors (all cross-sectionally percentile-ranked 0–100):
  1. Momentum     (35%) — 12-1 month return (Jegadeesh-Titman)
  2. Rel Strength (25%) — 63-day return vs. universe median
  3. Trend        (20%) — % of 20/50/100/200-day MAs price is above
  4. Volatility   (10%) — inverse of 20-day realised vol
  5. Liquidity    (10%) — 20-day avg dollar volume

Composite = weighted sum of the five percentile scores.
"""

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .universe import get_universe

logger = logging.getLogger(__name__)

_WEIGHTS = {
    "momentum": 0.35,
    "rs": 0.25,
    "trend": 0.20,
    "volatility": 0.10,
    "liquidity": 0.10,
}

_MA_WINDOWS = [20, 50, 100, 200]


@dataclass
class ScanResult:
    rank: int
    symbol: str
    score: float          # 0–100 composite
    momentum_score: float
    rs_score: float
    trend_score: float
    vol_score: float
    liquidity_score: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


class DailyScanner:
    """
    Scan a named universe and return the top_n ranked assets.

    Results are also persisted to platform.db (scanner_runs + scanner_rankings).
    """

    def __init__(self, persist: bool = True):
        self.persist = persist

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def scan(self, universe_name: str = "nasdaq100", top_n: int = 20,
             lookback_days: int = 280,
             weight_overrides: dict[str, float] | None = None) -> list[ScanResult]:
        symbols = get_universe(universe_name)
        stocks = [s for s in symbols if "/" not in s]
        cryptos = [s for s in symbols if "/" in s]

        logger.info("Scanning %s (%d stocks + %d crypto)",
                    universe_name, len(stocks), len(cryptos))

        from live_trader.data.fetcher import fetch_universe
        data = fetch_universe(stocks, cryptos, days=lookback_days)

        if not data:
            logger.error("No data returned for universe %s", universe_name)
            return []

        logger.info("Fetched data for %d / %d symbols", len(data), len(symbols))
        results = self._score(data, weight_overrides=weight_overrides)
        top = sorted(results, key=lambda r: r.score, reverse=True)[:top_n]
        for i, r in enumerate(top):
            r.rank = i + 1

        if self.persist and top:
            self._persist(universe_name, top_n, len(data), top)

        return top

    # ------------------------------------------------------------------ #
    #  Scoring
    # ------------------------------------------------------------------ #

    def _score(self, data: dict[str, pd.DataFrame],
               weight_overrides: dict[str, float] | None = None) -> list[ScanResult]:
        raw: dict[str, dict[str, float]] = {}
        for symbol, df in data.items():
            scores = self._compute_raw_scores(symbol, df)
            if scores is not None:
                raw[symbol] = scores

        if not raw:
            return []

        symbols = list(raw.keys())
        factor_names = ["momentum", "rs", "trend", "volatility", "liquidity"]

        # Cross-sectional percentile rank (0–100) for each factor
        ranked: dict[str, dict[str, float]] = {s: {} for s in symbols}
        for factor in factor_names:
            vals = np.array([raw[s].get(factor, np.nan) for s in symbols])
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                for s in symbols:
                    ranked[s][factor] = 50.0
                continue
            for i, sym in enumerate(symbols):
                v = vals[i]
                if not np.isfinite(v):
                    ranked[sym][factor] = 50.0
                else:
                    ranked[sym][factor] = float(
                        np.sum(finite <= v) / len(finite) * 100.0
                    )

        weights = dict(_WEIGHTS)
        if weight_overrides:
            weights.update({k: v for k, v in weight_overrides.items() if k in weights})
            total = sum(weights.values()) or 1.0
            weights = {k: v / total for k, v in weights.items()}

        results: list[ScanResult] = []
        for sym in symbols:
            r = ranked[sym]
            composite = sum(weights[f] * r[f] for f in weights)
            reason = _build_reason(r)
            results.append(ScanResult(
                rank=0,
                symbol=sym,
                score=round(composite, 1),
                momentum_score=round(r["momentum"], 1),
                rs_score=round(r["rs"], 1),
                trend_score=round(r["trend"], 1),
                vol_score=round(r["volatility"], 1),
                liquidity_score=round(r["liquidity"], 1),
                reason=reason,
            ))
        return results

    def _compute_raw_scores(self, symbol: str, df: pd.DataFrame
                            ) -> dict[str, float] | None:
        if len(df) < 22:
            return None
        close = df["close"]
        volume = df["volume"] if "volume" in df.columns else pd.Series(dtype=float)

        scores: dict[str, float] = {}

        # 1. Momentum: 12-month minus 1-month return
        if len(df) >= 253:
            start_12m = float(close.iloc[-252])
            start_1m = float(close.iloc[-21])
            end = float(close.iloc[-1])
            if start_12m > 0 and start_1m > 0:
                scores["momentum"] = (end / start_12m - 1.0) - (end / start_1m - 1.0)
            else:
                scores["momentum"] = 0.0
        elif len(df) >= 63:
            start = float(close.iloc[-min(63, len(df) - 1)])
            end = float(close.iloc[-1])
            scores["momentum"] = (end / start - 1.0) if start > 0 else 0.0
        else:
            scores["momentum"] = 0.0

        # 2. Relative Strength: 63-day return (vs. universe median, done cross-sec)
        if len(df) >= 63:
            s = float(close.iloc[-63])
            e = float(close.iloc[-1])
            scores["rs"] = (e / s - 1.0) if s > 0 else 0.0
        else:
            scores["rs"] = 0.0

        # 3. Trend: % of MAs price is above
        price = float(close.iloc[-1])
        above = 0
        total = 0
        for w in _MA_WINDOWS:
            if len(close) >= w:
                ma = float(close.rolling(w).mean().iloc[-1])
                total += 1
                if price > ma:
                    above += 1
        scores["trend"] = (above / total) if total > 0 else 0.5

        # 4. Volatility (inverse: lower vol → higher score)
        ret = close.pct_change().dropna()
        if len(ret) >= 20:
            vol = float(ret.iloc[-20:].std()) * np.sqrt(252)
            scores["volatility"] = -vol  # inverted: lower vol → higher raw score
        else:
            scores["volatility"] = -0.3

        # 5. Liquidity: 20-day average dollar volume
        if not volume.empty and len(volume) >= 20:
            avg_dv = float((close * volume).iloc[-20:].mean())
            scores["liquidity"] = avg_dv if avg_dv > 0 else 0.0
        else:
            scores["liquidity"] = 0.0

        return scores

    # ------------------------------------------------------------------ #
    #  Persistence
    # ------------------------------------------------------------------ #

    def _persist(self, universe_name: str, top_n: int, num_scanned: int,
                 results: list[ScanResult]) -> None:
        try:
            from quant_platform.core import database
            run_id = database.create_scanner_run(universe_name, top_n, num_scanned)
            database.save_scanner_rankings(run_id, [r.to_dict() for r in results])
            logger.info("Scanner results persisted (run_id=%s)", run_id[:8])
        except Exception:
            logger.exception("Failed to persist scanner results")


def _build_reason(scores: dict[str, float]) -> str:
    parts: list[str] = []
    if scores.get("momentum", 0) >= 70:
        parts.append("strong momentum")
    if scores.get("rs", 0) >= 70:
        parts.append("high relative strength")
    if scores.get("trend", 0) >= 75:
        parts.append("above all MAs")
    if scores.get("volatility", 0) >= 70:
        parts.append("low volatility")
    if not parts:
        top = max(scores, key=lambda k: scores.get(k, 0))
        parts.append(f"leading in {top.replace('_', ' ')}")
    return ", ".join(parts).capitalize()
