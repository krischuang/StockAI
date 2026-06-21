"""
P3 - Market Regime Detection Engine.

Detects the current market regime using four classification approaches:
  - rule_based   : VIX + trend + breadth thresholds (default, most transparent)
  - hmm          : Gaussian Hidden Markov Model (hmmlearn)
  - clustering   : K-Means on (return, vol, breadth) features
  - ml           : Random Forest classifier trained on labelled history

Regime types
────────────
  bull_trend     : SPY uptrend, low vol, breadth positive
  bear_trend     : SPY downtrend, high vol
  sideways       : Low directional trend, moderate vol
  high_volatility: VIX > 25, wide daily swings
  low_volatility : VIX < 13, narrow ranges
  risk_on        : Breadth expanding, growth leading
  risk_off       : Breadth contracting, defensives leading
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ── Regime taxonomy ───────────────────────────────────────────────────────────

class RegimeType(str, Enum):
    BULL_TREND      = "bull_trend"
    BEAR_TREND      = "bear_trend"
    SIDEWAYS        = "sideways"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY  = "low_volatility"
    RISK_ON         = "risk_on"
    RISK_OFF        = "risk_off"
    UNKNOWN         = "unknown"


@dataclass
class RegimeState:
    regime: RegimeType
    confidence: float               # [0, 1]
    method: str                     # which classifier produced this
    detected_at: str
    features: dict[str, float]      # raw feature values used
    history: list[dict] = field(default_factory=list)   # recent regime sequence

    def to_dict(self) -> dict:
        return {
            "regime": self.regime.value,
            "confidence": round(self.confidence, 4),
            "method": self.method,
            "detected_at": self.detected_at,
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "history": self.history,
        }


# ── Feature extraction ────────────────────────────────────────────────────────

_BENCHMARK = "SPY"
_VIX_TICKER = "^VIX"

_FEATURE_WINDOW_SHORT = 20
_FEATURE_WINDOW_LONG  = 200


def fetch_regime_features(lookback_days: int = 504) -> pd.DataFrame:
    """
    Download SPY + VIX and compute regime features.

    Returns a DataFrame (index=date) with columns:
      spy_ret_1d, spy_ret_20d, spy_ret_60d,
      vol_20d, vol_60d,
      above_200d_sma (0/1 for SPY itself),
      vix, vix_change_20d,
      breadth_score   (simulated from SPY sector ETFs)
      trend_strength  (ADX proxy)
    """
    end = pd.Timestamp.today()
    start = end - pd.Timedelta(days=lookback_days + 30)

    tickers = [_BENCHMARK, _VIX_TICKER,
               "XLK", "XLV", "XLF", "XLE", "XLI", "XLP", "XLU", "XLB", "XLRE"]
    try:
        raw = yf.download(tickers, start=start.strftime("%Y-%m-%d"),
                          end=end.strftime("%Y-%m-%d"),
                          auto_adjust=True, progress=False)
    except Exception as exc:
        logger.error("Failed to fetch regime data: %s", exc)
        return pd.DataFrame()

    def _close(ticker: str) -> pd.Series | None:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                return raw["Close"][ticker].dropna()
            return raw["Close"].dropna()
        except Exception:
            return None

    spy = _close(_BENCHMARK)
    vix = _close(_VIX_TICKER)
    if spy is None or spy.empty:
        return pd.DataFrame()

    spy_ret = spy.pct_change()
    df = pd.DataFrame(index=spy.index)

    df["spy_ret_1d"]  = spy_ret
    df["spy_ret_20d"] = spy.pct_change(20)
    df["spy_ret_60d"] = spy.pct_change(60)
    df["vol_20d"]     = spy_ret.rolling(20).std() * np.sqrt(252)
    df["vol_60d"]     = spy_ret.rolling(60).std() * np.sqrt(252)
    df["above_200d"]  = (spy > spy.rolling(200, min_periods=100).mean()).astype(float)

    if vix is not None and not vix.empty:
        vix_aligned = vix.reindex(df.index, method="ffill")
        df["vix"] = vix_aligned
        df["vix_chg_20d"] = vix_aligned.pct_change(20)
    else:
        df["vix"]         = 20.0
        df["vix_chg_20d"] = 0.0

    # Breadth proxy: fraction of sector ETFs above their 50-day MA
    sector_etfs = ["XLK", "XLV", "XLF", "XLE", "XLI", "XLP", "XLU", "XLB", "XLRE"]
    breadth_series: list[pd.Series] = []
    for etf in sector_etfs:
        s = _close(etf)
        if s is not None and not s.empty:
            ma50 = s.rolling(50, min_periods=25).mean()
            breadth_series.append((s > ma50).astype(float).reindex(df.index, method="ffill"))
    if breadth_series:
        df["breadth"] = pd.concat(breadth_series, axis=1).mean(axis=1)
    else:
        df["breadth"] = 0.5

    # Trend strength: |spy_ret_20d| / vol_20d (directional signal-to-noise)
    df["trend_strength"] = (df["spy_ret_20d"].abs() / df["vol_20d"].clip(lower=0.001))

    df = df.dropna(subset=["spy_ret_1d", "vol_20d"])
    return df.tail(lookback_days)


# ── Rule-based classifier ─────────────────────────────────────────────────────

def _classify_rule_based(features: dict[str, float]) -> tuple[RegimeType, float]:
    vix              = features.get("vix", 20.0)
    vol_20d          = features.get("vol_20d", 0.15)
    spy_ret_20d      = features.get("spy_ret_20d", 0.0)
    spy_ret_60d      = features.get("spy_ret_60d", 0.0)
    above_200d       = features.get("above_200d", 1.0)
    breadth          = features.get("breadth", 0.5)
    trend_strength   = features.get("trend_strength", 1.0)

    # High volatility overrides everything
    if vix > 30 or vol_20d > 0.35:
        conf = min(1.0, max(0.5, (vix - 25) / 20 + (vol_20d - 0.25) / 0.2))
        return RegimeType.HIGH_VOLATILITY, round(conf, 3)

    # Crisis: sharp drawdown + high vol
    if spy_ret_20d < -0.08 and vix > 25:
        return RegimeType.BEAR_TREND, 0.85

    # Low vol regime
    if vix < 13 and vol_20d < 0.10:
        return RegimeType.LOW_VOLATILITY, 0.80

    # Bear trend
    if above_200d < 0.5 and spy_ret_60d < -0.05:
        conf = min(0.90, 0.60 + abs(spy_ret_60d))
        return RegimeType.BEAR_TREND, round(conf, 3)

    # Bull trend
    if above_200d > 0.5 and spy_ret_60d > 0.03 and breadth > 0.55:
        conf = min(0.90, 0.60 + spy_ret_60d + (breadth - 0.5))
        return RegimeType.BULL_TREND, round(conf, 3)

    # Risk on / Risk off based on breadth
    if breadth > 0.65:
        return RegimeType.RISK_ON, round(0.55 + (breadth - 0.65), 3)
    if breadth < 0.35:
        return RegimeType.RISK_OFF, round(0.55 + (0.35 - breadth), 3)

    # Default: sideways
    conf = max(0.40, 1.0 - trend_strength / 2.0)
    return RegimeType.SIDEWAYS, round(min(0.75, conf), 3)


# ── HMM classifier ────────────────────────────────────────────────────────────

def _classify_hmm(features_df: pd.DataFrame) -> tuple[RegimeType, float]:
    """
    Gaussian HMM with 4 states trained on (spy_ret_1d, vol_20d, breadth).
    States are labelled by their mean return: highest=bull, lowest=bear, etc.
    Requires hmmlearn; falls back to rule-based if unavailable.
    """
    try:
        from hmmlearn.hmm import GaussianHMM   # type: ignore
    except ImportError:
        logger.debug("hmmlearn not installed — falling back to rule-based")
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)

    cols = ["spy_ret_1d", "vol_20d", "breadth"]
    X = features_df[cols].dropna().values

    if len(X) < 100:
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)

    try:
        model = GaussianHMM(n_components=4, covariance_type="diag",
                            n_iter=200, random_state=42)
        model.fit(X)
        states = model.predict(X)
        current_state = int(states[-1])

        # Label states by their mean return (highest → bull, lowest → bear)
        state_means = [X[states == s, 0].mean() if (states == s).any() else 0.0
                       for s in range(4)]
        ranked = sorted(range(4), key=lambda i: state_means[i])
        # ranked[0]=bear, ranked[1]=sideways_low, ranked[2]=sideways_high, ranked[3]=bull
        label_map = {
            ranked[0]: RegimeType.BEAR_TREND,
            ranked[1]: RegimeType.SIDEWAYS,
            ranked[2]: RegimeType.RISK_ON,
            ranked[3]: RegimeType.BULL_TREND,
        }
        regime = label_map.get(current_state, RegimeType.UNKNOWN)

        # Confidence from posterior probability
        log_prob, posteriors = model.score_samples(X)
        confidence = float(posteriors[-1, current_state])
        return regime, round(confidence, 3)

    except Exception as exc:
        logger.debug("HMM failed: %s", exc)
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)


# ── K-Means classifier ────────────────────────────────────────────────────────

def _classify_kmeans(features_df: pd.DataFrame) -> tuple[RegimeType, float]:
    """
    K-Means clustering on (spy_ret_20d, vol_20d, breadth).
    Clusters are labelled by centroid characteristics.
    """
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)

    cols = ["spy_ret_20d", "vol_20d", "breadth"]
    data = features_df[cols].dropna()
    if len(data) < 60:
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)

    scaler = StandardScaler()
    X = scaler.fit_transform(data.values)

    km = KMeans(n_clusters=5, random_state=42, n_init=10)
    km.fit(X)
    current_cluster = int(km.predict(X[-1:, :])[0])

    # Label clusters by centroid (after inverse-transform)
    centroids = scaler.inverse_transform(km.cluster_centers_)
    # centroids columns: [spy_ret_20d, vol_20d, breadth]

    def _label_centroid(c: np.ndarray) -> RegimeType:
        ret, vol, breadth = c[0], c[1], c[2]
        if vol > 0.30:
            return RegimeType.HIGH_VOLATILITY
        if ret < -0.05:
            return RegimeType.BEAR_TREND
        if ret > 0.05 and breadth > 0.60:
            return RegimeType.BULL_TREND
        if breadth > 0.60:
            return RegimeType.RISK_ON
        if breadth < 0.40:
            return RegimeType.RISK_OFF
        return RegimeType.SIDEWAYS

    cluster_labels = [_label_centroid(centroids[i]) for i in range(5)]
    regime = cluster_labels[current_cluster]

    # Confidence: inverse distance to nearest centroid vs all others
    dists = np.linalg.norm(X[-1:, :] - km.cluster_centers_, axis=1)
    min_d = dists[current_cluster]
    confidence = float(np.exp(-min_d) / np.sum(np.exp(-dists)))
    return regime, round(confidence, 3)


# ── ML classifier ─────────────────────────────────────────────────────────────

def _classify_ml(features_df: pd.DataFrame) -> tuple[RegimeType, float]:
    """
    Random Forest trained on rule-based labels of historical data.
    Self-supervised: generates training labels from rule-based, then predicts
    the current point with a richer model.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)

    cols = ["spy_ret_1d", "spy_ret_20d", "spy_ret_60d",
            "vol_20d", "vol_60d", "vix", "vix_chg_20d",
            "breadth", "trend_strength", "above_200d"]
    data = features_df[cols].dropna()
    if len(data) < 100:
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)

    # Generate labels from rule-based
    labels = data.apply(lambda row: _classify_rule_based(row.to_dict())[0].value, axis=1)

    X = data.values
    y = labels.values

    try:
        clf = RandomForestClassifier(n_estimators=100, random_state=42,
                                     max_depth=6, n_jobs=-1)
        clf.fit(X[:-1], y[:-1])

        pred_proba = clf.predict_proba(X[-1:])[0]
        classes = clf.classes_
        best_idx = int(np.argmax(pred_proba))
        regime = RegimeType(classes[best_idx])
        confidence = float(pred_proba[best_idx])
        return regime, round(confidence, 3)
    except Exception as exc:
        logger.debug("ML classifier failed: %s", exc)
        row = features_df.iloc[-1].to_dict()
        return _classify_rule_based(row)


# ── Main detector ─────────────────────────────────────────────────────────────

class RegimeDetector:
    """
    Detects the current market regime.

    Parameters
    ----------
    method : 'rule_based' | 'hmm' | 'clustering' | 'ml'
    """

    METHODS = ("rule_based", "hmm", "clustering", "ml")

    def __init__(self, method: str = "rule_based") -> None:
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Choose from {self.METHODS}")
        self.method = method
        self._features_df: pd.DataFrame | None = None
        self._last_fetch: datetime | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, refresh: bool = False) -> RegimeState:
        """Return the current market regime."""
        self._maybe_refresh(refresh)

        if self._features_df is None or self._features_df.empty:
            return RegimeState(
                regime=RegimeType.UNKNOWN,
                confidence=0.0,
                method=self.method,
                detected_at=datetime.utcnow().isoformat(),
                features={},
                history=[],
            )

        latest_features = self._features_df.iloc[-1].to_dict()
        regime, confidence = self._classify(latest_features)

        # Build a short history (last 20 trading days)
        history = self._build_history(20)

        return RegimeState(
            regime=regime,
            confidence=confidence,
            method=self.method,
            detected_at=datetime.utcnow().isoformat(),
            features={
                k: float(v) for k, v in latest_features.items()
                if isinstance(v, (int, float, np.floating)) and np.isfinite(float(v))
            },
            history=history,
        )

    def detect_all_methods(self) -> dict[str, dict]:
        """Run all four methods and return a comparison."""
        self._maybe_refresh(False)
        if self._features_df is None or self._features_df.empty:
            return {}

        results: dict[str, dict] = {}
        latest = self._features_df.iloc[-1].to_dict()

        for method in self.METHODS:
            try:
                regime, conf = self._classify_with_method(method, latest)
                results[method] = {"regime": regime.value, "confidence": round(conf, 4)}
            except Exception as exc:
                results[method] = {"regime": "unknown", "confidence": 0.0, "error": str(exc)}

        # Majority vote
        votes: dict[str, float] = {}
        for r in results.values():
            votes[r["regime"]] = votes.get(r["regime"], 0.0) + r["confidence"]
        consensus = max(votes, key=lambda k: votes[k]) if votes else "unknown"
        results["consensus"] = {
            "regime": consensus,
            "confidence": round(votes.get(consensus, 0.0) / len(results), 4),
        }

        return results

    def get_history_df(self, days: int = 252) -> pd.DataFrame:
        """Return a DataFrame of daily regime classifications."""
        self._maybe_refresh(False)
        if self._features_df is None or self._features_df.empty:
            return pd.DataFrame()

        records = []
        for dt, row in self._features_df.tail(days).iterrows():
            regime, conf = _classify_rule_based(row.to_dict())
            records.append({
                "date": str(dt)[:10],
                "regime": regime.value,
                "confidence": round(conf, 3),
                "vix": round(row.get("vix", 0), 2),
                "spy_ret_20d": round(row.get("spy_ret_20d", 0) * 100, 2),
                "breadth": round(row.get("breadth", 0), 3),
            })
        return pd.DataFrame(records)

    # ── Internal ───────────────────────────────────────────────────────────────

    def _maybe_refresh(self, force: bool) -> None:
        stale = (
            self._features_df is None
            or force
            or self._last_fetch is None
            or (datetime.utcnow() - self._last_fetch) > timedelta(hours=4)
        )
        if stale:
            try:
                self._features_df = fetch_regime_features()
                self._last_fetch = datetime.utcnow()
            except Exception as exc:
                logger.error("Regime feature fetch failed: %s", exc)

    def _classify(self, features: dict) -> tuple[RegimeType, float]:
        return self._classify_with_method(self.method, features)

    def _classify_with_method(
        self, method: str, features: dict
    ) -> tuple[RegimeType, float]:
        if method == "rule_based":
            return _classify_rule_based(features)
        if method == "hmm":
            if self._features_df is not None:
                return _classify_hmm(self._features_df)
            return _classify_rule_based(features)
        if method == "clustering":
            if self._features_df is not None:
                return _classify_kmeans(self._features_df)
            return _classify_rule_based(features)
        if method == "ml":
            if self._features_df is not None:
                return _classify_ml(self._features_df)
            return _classify_rule_based(features)
        return _classify_rule_based(features)

    def _build_history(self, days: int) -> list[dict]:
        if self._features_df is None or self._features_df.empty:
            return []
        records = []
        for dt, row in self._features_df.tail(days).iterrows():
            regime, conf = _classify_rule_based(row.to_dict())
            records.append({
                "date": str(dt)[:10],
                "regime": regime.value,
                "confidence": round(conf, 3),
            })
        return records
