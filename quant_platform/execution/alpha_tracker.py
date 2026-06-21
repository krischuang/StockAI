"""
Live Alpha Tracking.

Tracks expected vs. actual strategy performance (Sharpe, drawdown, turnover,
win rate) and computes a drift score.  When drift exceeds a threshold the
strategy is promoted to WATCHLIST or DEGRADED status, an alert is persisted
to the database, and further live-readiness promotion is blocked.

Usage
─────
tracker = AlphaTracker()
tracker.update(
    strategy_id="strat-abc",
    expected_sharpe=1.2, actual_sharpe=0.9,
    expected_drawdown=0.08, actual_drawdown=0.14,
    expected_turnover=0.20, actual_turnover=0.22,
    expected_win_rate=0.55, actual_win_rate=0.50,
)
state = tracker.get_state("strat-abc")
print(state.status)  # NOMINAL / WATCHLIST / DEGRADED
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum

from ..core import database

logger = logging.getLogger(__name__)


# ── Status ────────────────────────────────────────────────────────────────────

class AlphaStatus(StrEnum):
    NOMINAL   = "nominal"
    WATCHLIST = "watchlist"
    DEGRADED  = "degraded"


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class AlphaTrackingConfig:
    watchlist_drift_threshold: float = 0.25   # drift score → WATCHLIST
    degraded_drift_threshold: float  = 0.50   # drift score → DEGRADED

    # Per-metric weights for drift score computation
    sharpe_weight:    float = 0.40
    drawdown_weight:  float = 0.30
    turnover_weight:  float = 0.15
    win_rate_weight:  float = 0.15


# ── State ─────────────────────────────────────────────────────────────────────

@dataclass
class AlphaTrackingState:
    strategy_id:       str
    expected_sharpe:   float
    actual_sharpe:     float
    expected_drawdown: float
    actual_drawdown:   float
    expected_turnover: float
    actual_turnover:   float
    expected_win_rate: float
    actual_win_rate:   float
    drift_score:       float
    status:            AlphaStatus
    last_updated:      str = ""
    alert_sent:        bool = False


# ── Tracker ───────────────────────────────────────────────────────────────────

class AlphaTracker:
    """
    Per-strategy drift detector.

    Computes a weighted drift score from the deviation between expected and
    actual performance metrics.  A drift score of 0 means perfect alignment;
    1.0 means every metric deviated by 100% from its expectation.
    """

    def __init__(self, config: AlphaTrackingConfig | None = None) -> None:
        self.cfg = config or AlphaTrackingConfig()

    def update(
        self,
        strategy_id: str,
        expected_sharpe:   float,
        actual_sharpe:     float,
        expected_drawdown: float,
        actual_drawdown:   float,
        expected_turnover: float,
        actual_turnover:   float,
        expected_win_rate: float,
        actual_win_rate:   float,
    ) -> AlphaTrackingState:
        """
        Compute drift, classify status, persist to DB, emit alert if needed.
        Returns the updated AlphaTrackingState.
        """
        drift = self._compute_drift(
            expected_sharpe, actual_sharpe,
            expected_drawdown, actual_drawdown,
            expected_turnover, actual_turnover,
            expected_win_rate, actual_win_rate,
        )
        old_state = self._load_state(strategy_id)
        old_status = old_state.status if old_state else AlphaStatus.NOMINAL

        if drift >= self.cfg.degraded_drift_threshold:
            new_status = AlphaStatus.DEGRADED
        elif drift >= self.cfg.watchlist_drift_threshold:
            new_status = AlphaStatus.WATCHLIST
        else:
            new_status = AlphaStatus.NOMINAL

        try:
            database.upsert_alpha_tracking_state(
                strategy_id,
                expected_sharpe=expected_sharpe,
                actual_sharpe=actual_sharpe,
                expected_drawdown=expected_drawdown,
                actual_drawdown=actual_drawdown,
                expected_turnover=expected_turnover,
                actual_turnover=actual_turnover,
                expected_win_rate=expected_win_rate,
                actual_win_rate=actual_win_rate,
                drift_score=drift,
                status=new_status.value,
                alert_sent=0,
            )
        except Exception as exc:
            logger.warning("Alpha tracking DB write failed: %s", exc)

        if new_status != old_status:
            self._emit_alert(strategy_id, drift, old_status, new_status)
            logger.warning(
                "Alpha drift [%s]: drift=%.3f status %s → %s",
                strategy_id, drift, old_status, new_status,
            )

        from datetime import datetime
        return AlphaTrackingState(
            strategy_id=strategy_id,
            expected_sharpe=expected_sharpe,
            actual_sharpe=actual_sharpe,
            expected_drawdown=expected_drawdown,
            actual_drawdown=actual_drawdown,
            expected_turnover=expected_turnover,
            actual_turnover=actual_turnover,
            expected_win_rate=expected_win_rate,
            actual_win_rate=actual_win_rate,
            drift_score=drift,
            status=new_status,
            last_updated=datetime.utcnow().isoformat(),
        )

    def get_state(self, strategy_id: str) -> AlphaTrackingState | None:
        row = self._load_state(strategy_id)
        return row

    # ── Internal ──────────────────────────────────────────────────────────────

    def _compute_drift(
        self,
        exp_sharpe: float, act_sharpe: float,
        exp_dd: float, act_dd: float,
        exp_turn: float, act_turn: float,
        exp_wr: float, act_wr: float,
    ) -> float:
        """Weighted mean absolute relative deviation across all metrics."""
        def _rel_dev(expected: float, actual: float) -> float:
            if abs(expected) < 1e-9:
                return 0.0
            return min(abs(actual - expected) / abs(expected), 1.0)

        c = self.cfg
        score = (
            c.sharpe_weight   * _rel_dev(exp_sharpe, act_sharpe)
            + c.drawdown_weight * _rel_dev(exp_dd, act_dd)
            + c.turnover_weight * _rel_dev(exp_turn, act_turn)
            + c.win_rate_weight * _rel_dev(exp_wr, act_wr)
        )
        return round(min(score, 1.0), 4)

    def _load_state(self, strategy_id: str) -> AlphaTrackingState | None:
        try:
            row = database.get_alpha_tracking_state(strategy_id)
        except Exception:
            return None
        if not row:
            return None
        return AlphaTrackingState(
            strategy_id=strategy_id,
            expected_sharpe=row.get("expected_sharpe", 0),
            actual_sharpe=row.get("actual_sharpe", 0),
            expected_drawdown=row.get("expected_drawdown", 0),
            actual_drawdown=row.get("actual_drawdown", 0),
            expected_turnover=row.get("expected_turnover", 0),
            actual_turnover=row.get("actual_turnover", 0),
            expected_win_rate=row.get("expected_win_rate", 0),
            actual_win_rate=row.get("actual_win_rate", 0),
            drift_score=row.get("drift_score", 0),
            status=AlphaStatus(row.get("status", "nominal")),
            last_updated=row.get("last_updated", ""),
            alert_sent=bool(row.get("alert_sent", 0)),
        )

    def _emit_alert(
        self,
        strategy_id: str,
        drift: float,
        old_status: AlphaStatus,
        new_status: AlphaStatus,
    ) -> None:
        msg = (
            f"Strategy '{strategy_id}' alpha drift detected: "
            f"score={drift:.3f}, status {old_status} → {new_status}. "
            f"Review actual vs expected performance metrics."
        )
        if new_status in (AlphaStatus.WATCHLIST, AlphaStatus.DEGRADED):
            logger.critical(msg)
        try:
            database.save_alpha_tracking_alert(
                strategy_id=strategy_id,
                alert_type=new_status.value,
                drift_score=drift,
                old_status=old_status.value,
                new_status=new_status.value,
                message=msg,
            )
        except Exception as exc:
            logger.warning("Alpha tracking alert DB write failed: %s", exc)
