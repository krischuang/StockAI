"""
P5 - Alpha Decay Detector.

Continuously monitors live/approved alphas for performance degradation.
Triggers automatic retirement when decay signals are detected.

Decay signals
─────────────
  1. Rolling Sharpe degradation  : 60-day Sharpe drops below 0.3
  2. Drawdown breach             : Drawdown > configured max_dd threshold
  3. Consecutive losses          : >10 consecutive negative days
  4. CUSUM drift                 : Cumulative sum of residuals signals regime change
  5. OOS Sharpe collapse         : Recent OOS Sharpe < 50% of original IS Sharpe
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ..core import database

logger = logging.getLogger(__name__)


@dataclass
class DecaySignal:
    alpha_id: str
    signal_type: str            # which decay check triggered
    severity: str               # warning | critical
    metric_name: str
    current_value: float
    threshold: float
    recommendation: str         # "watch" | "pause" | "retire"
    detected_at: str


@dataclass
class DecayReport:
    checked_at: str
    n_checked: int
    n_healthy: int
    n_warning: int
    n_critical: int
    signals: list[DecaySignal]
    retired_ids: list[str]

    def to_dict(self) -> dict:
        return {
            "checked_at": self.checked_at,
            "n_checked": self.n_checked,
            "n_healthy": self.n_healthy,
            "n_warning": self.n_warning,
            "n_critical": self.n_critical,
            "signals": [
                {
                    "alpha_id": s.alpha_id,
                    "signal_type": s.signal_type,
                    "severity": s.severity,
                    "metric_name": s.metric_name,
                    "current_value": round(s.current_value, 4),
                    "threshold": round(s.threshold, 4),
                    "recommendation": s.recommendation,
                    "detected_at": s.detected_at,
                }
                for s in self.signals
            ],
            "retired_ids": self.retired_ids,
        }


class AlphaDecayDetector:
    """
    Monitors alpha performance and detects decay.

    Parameters
    ----------
    rolling_window_days : Days for rolling Sharpe computation
    min_sharpe          : Rolling Sharpe below this → warning
    critical_sharpe     : Rolling Sharpe below this → retire
    max_drawdown_pct    : Max drawdown threshold (negative, e.g. -20.0)
    max_consecutive_losses : Consecutive loss days → warning
    cusum_threshold     : CUSUM drift threshold
    auto_retire         : Automatically retire critical alphas
    """

    def __init__(
        self,
        rolling_window_days: int = 60,
        min_sharpe: float = 0.30,
        critical_sharpe: float = -0.20,
        max_drawdown_pct: float = -20.0,
        max_consecutive_losses: int = 10,
        cusum_threshold: float = 3.0,
        auto_retire: bool = False,
    ) -> None:
        self.rolling_window = rolling_window_days
        self.min_sharpe = min_sharpe
        self.critical_sharpe = critical_sharpe
        self.max_drawdown_pct = max_drawdown_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.cusum_threshold = cusum_threshold
        self.auto_retire = auto_retire

    def run(self) -> DecayReport:
        """Check all live/approved alphas for decay signals."""
        now = datetime.utcnow().isoformat()
        signals: list[DecaySignal] = []
        retired_ids: list[str] = []

        # Fetch alphas with backtest results
        alphas = database.get_alpha_candidates_with_results(
            statuses=["accepted", "live", "approved"]
        )

        for alpha in alphas:
            alpha_id = alpha.get("id", "")
            alpha_signals = self._check_alpha(alpha)
            signals.extend(alpha_signals)

            # Auto-retire if any critical signal
            if self.auto_retire:
                critical = [s for s in alpha_signals if s.severity == "critical"]
                if critical:
                    database.update_alpha_status(alpha_id, "retired")
                    retired_ids.append(alpha_id)
                    logger.info("Auto-retired alpha %s: %s",
                                alpha_id, critical[0].signal_type)

        n_warning  = sum(1 for s in signals if s.severity == "warning")
        n_critical = sum(1 for s in signals if s.severity == "critical")
        unique_with_signals = len({s.alpha_id for s in signals})

        return DecayReport(
            checked_at=now,
            n_checked=len(alphas),
            n_healthy=len(alphas) - unique_with_signals,
            n_warning=n_warning,
            n_critical=n_critical,
            signals=signals,
            retired_ids=retired_ids,
        )

    def _check_alpha(self, alpha: dict) -> list[DecaySignal]:
        signals: list[DecaySignal] = []
        alpha_id = alpha.get("id", "")
        formula_str = alpha.get("formula_str", "")

        results = alpha.get("backtest_results", {})
        if not results:
            return []

        equity_curve = results.get("equity_curve")
        if not equity_curve or len(equity_curve) < 30:
            return []

        equity = np.array(equity_curve, dtype=float)
        rets = np.diff(equity) / np.maximum(equity[:-1], 1e-9)
        rets = rets[np.isfinite(rets)]

        if len(rets) < 20:
            return []

        now_str = datetime.utcnow().isoformat()

        # 1. Rolling Sharpe
        recent = rets[-self.rolling_window:]
        if len(recent) >= 20:
            ann_ret = float(np.mean(recent)) * 252
            ann_vol = float(np.std(recent)) * np.sqrt(252) + 1e-9
            rolling_sharpe = (ann_ret - 0.05) / ann_vol

            if rolling_sharpe < self.critical_sharpe:
                signals.append(DecaySignal(
                    alpha_id=alpha_id,
                    signal_type="rolling_sharpe_collapse",
                    severity="critical",
                    metric_name="rolling_sharpe_60d",
                    current_value=rolling_sharpe,
                    threshold=self.critical_sharpe,
                    recommendation="retire",
                    detected_at=now_str,
                ))
            elif rolling_sharpe < self.min_sharpe:
                signals.append(DecaySignal(
                    alpha_id=alpha_id,
                    signal_type="rolling_sharpe_degradation",
                    severity="warning",
                    metric_name="rolling_sharpe_60d",
                    current_value=rolling_sharpe,
                    threshold=self.min_sharpe,
                    recommendation="watch",
                    detected_at=now_str,
                ))

        # 2. Drawdown
        peak = np.maximum.accumulate(equity)
        dd = (equity - peak) / peak * 100
        current_dd = float(dd[-1])
        if current_dd < self.max_drawdown_pct:
            signals.append(DecaySignal(
                alpha_id=alpha_id,
                signal_type="drawdown_breach",
                severity="critical" if current_dd < self.max_drawdown_pct * 1.5 else "warning",
                metric_name="current_drawdown_pct",
                current_value=current_dd,
                threshold=self.max_drawdown_pct,
                recommendation="pause" if current_dd > self.max_drawdown_pct * 1.5 else "retire",
                detected_at=now_str,
            ))

        # 3. Consecutive losses
        daily_ret_signs = np.sign(rets[-30:])  # last 30 days
        max_consec = _max_consecutive(daily_ret_signs, -1)
        if max_consec >= self.max_consecutive_losses:
            signals.append(DecaySignal(
                alpha_id=alpha_id,
                signal_type="consecutive_losses",
                severity="warning",
                metric_name="max_consecutive_losses_30d",
                current_value=float(max_consec),
                threshold=float(self.max_consecutive_losses),
                recommendation="watch",
                detected_at=now_str,
            ))

        # 4. CUSUM drift detection
        cusum = _cusum(rets)
        if float(np.max(np.abs(cusum))) > self.cusum_threshold:
            signals.append(DecaySignal(
                alpha_id=alpha_id,
                signal_type="cusum_drift",
                severity="warning",
                metric_name="cusum_max_abs",
                current_value=float(np.max(np.abs(cusum))),
                threshold=self.cusum_threshold,
                recommendation="watch",
                detected_at=now_str,
            ))

        # 5. OOS vs IS Sharpe collapse
        is_sharpe  = float(results.get("is_sharpe", 0) or 0)
        oos_sharpe = float(results.get("oos_sharpe", 0) or 0)
        if is_sharpe > 0.3 and oos_sharpe < is_sharpe * 0.50:
            signals.append(DecaySignal(
                alpha_id=alpha_id,
                signal_type="oos_sharpe_collapse",
                severity="warning",
                metric_name="oos_to_is_sharpe_ratio",
                current_value=oos_sharpe / is_sharpe,
                threshold=0.50,
                recommendation="watch",
                detected_at=now_str,
            ))

        return signals


# ── Helpers ───────────────────────────────────────────────────────────────────

def _max_consecutive(arr: np.ndarray, value: int) -> int:
    """Find the longest run of `value` in arr."""
    max_run = current_run = 0
    for x in arr:
        if x == value:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0
    return max_run


def _cusum(returns: np.ndarray, k: float = 0.5) -> np.ndarray:
    """Page's CUSUM test for drift detection."""
    mu = float(np.mean(returns))
    sigma = float(np.std(returns)) + 1e-9
    normalised = (returns - mu) / sigma
    s_pos = np.zeros(len(normalised))
    s_neg = np.zeros(len(normalised))
    for i in range(1, len(normalised)):
        s_pos[i] = max(0, s_pos[i-1] + normalised[i] - k)
        s_neg[i] = max(0, s_neg[i-1] - normalised[i] - k)
    return np.maximum(s_pos, s_neg)
