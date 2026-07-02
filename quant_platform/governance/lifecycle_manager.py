"""
Autonomous Strategy Lifecycle Manager.

Unified 10-state lifecycle machine that manages strategies from initial
candidate evaluation through to retirement or archival.

States
──────
  CANDIDATE    → newly discovered alpha, not yet validated
  VALIDATING   → running backtest / WFO / Monte Carlo pipeline
  PAPER        → running paper trading simulation
  SHADOW       → running shadow mode on live data (no real orders)
  ACTIVE       → live and performing as expected
  WATCHLIST    → soft performance decay detected
  DEGRADED     → hard decay; signals still generated but flagged
  PAUSED       → suspended; under investigation
  RETIRED      → permanently decommissioned
  ARCHIVED     → historical record; excluded from all processes

Automatic transitions
──────────────────────
  CANDIDATE  → VALIDATING   : triggered by research loop
  VALIDATING → PAPER        : validation pipeline passed
  VALIDATING → RETIRED      : validation pipeline failed
  PAPER      → SHADOW       : paper metrics met thresholds
  SHADOW     → ACTIVE       : shadow metrics met readiness thresholds
  ACTIVE     → WATCHLIST    : soft decay (single indicator)
  ACTIVE     → DEGRADED     : hard decay (2+ indicators or severe)
  WATCHLIST  → ACTIVE       : recovery over N days
  WATCHLIST  → DEGRADED     : continued deterioration
  DEGRADED   → PAUSED       : negative alpha; auto-pause
  PAUSED     → RETIRED      : paused too long without recovery
  RETIRED    → ARCHIVED     : manual archival after N days
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from ..core import database

logger = logging.getLogger(__name__)


# ── States ────────────────────────────────────────────────────────────────────

class StrategyLifecycleState(StrEnum):
    CANDIDATE  = "candidate"
    VALIDATING = "validating"
    PAPER      = "paper"
    SHADOW     = "shadow"
    ACTIVE     = "active"
    WATCHLIST  = "watchlist"
    DEGRADED   = "degraded"
    PAUSED     = "paused"
    RETIRED    = "retired"
    ARCHIVED   = "archived"


# Terminal states that accept no further transitions
_TERMINAL = frozenset({StrategyLifecycleState.ARCHIVED})

# Valid transitions map
#
# NOTE (Phase 4.7 follow-up): SHADOW <-> WATCHLIST/DEGRADED edges were added so
# the shadow_decay_check pipeline step can flag a materially-degraded shadow
# session before it ever reaches live-readiness evaluation, and recover back
# into SHADOW once performance normalizes — mirroring the existing
# ACTIVE <-> WATCHLIST/DEGRADED pattern. No existing edges were removed.
_TRANSITIONS: dict[StrategyLifecycleState, set[StrategyLifecycleState]] = {
    StrategyLifecycleState.CANDIDATE:  {StrategyLifecycleState.VALIDATING, StrategyLifecycleState.RETIRED},
    StrategyLifecycleState.VALIDATING: {StrategyLifecycleState.PAPER, StrategyLifecycleState.RETIRED},
    StrategyLifecycleState.PAPER:      {StrategyLifecycleState.SHADOW, StrategyLifecycleState.RETIRED, StrategyLifecycleState.VALIDATING},
    StrategyLifecycleState.SHADOW:     {StrategyLifecycleState.ACTIVE, StrategyLifecycleState.PAPER, StrategyLifecycleState.RETIRED, StrategyLifecycleState.WATCHLIST, StrategyLifecycleState.DEGRADED},
    StrategyLifecycleState.ACTIVE:     {StrategyLifecycleState.WATCHLIST, StrategyLifecycleState.DEGRADED, StrategyLifecycleState.PAUSED, StrategyLifecycleState.RETIRED},
    StrategyLifecycleState.WATCHLIST:  {StrategyLifecycleState.ACTIVE, StrategyLifecycleState.DEGRADED, StrategyLifecycleState.PAUSED, StrategyLifecycleState.SHADOW},
    StrategyLifecycleState.DEGRADED:   {StrategyLifecycleState.PAUSED, StrategyLifecycleState.RETIRED, StrategyLifecycleState.WATCHLIST, StrategyLifecycleState.SHADOW},
    StrategyLifecycleState.PAUSED:     {StrategyLifecycleState.ACTIVE, StrategyLifecycleState.RETIRED},
    StrategyLifecycleState.RETIRED:    {StrategyLifecycleState.ARCHIVED},
    StrategyLifecycleState.ARCHIVED:   set(),
}


# ── Promotion / degradation thresholds ────────────────────────────────────────

@dataclass
class LifecycleThresholds:
    # CANDIDATE → VALIDATING (auto-trigger after discovery)
    auto_validate: bool = True

    # VALIDATING → PAPER
    min_pipeline_score: float = 0.40

    # PAPER → SHADOW
    min_paper_sharpe: float = 0.5
    min_paper_days: int = 10

    # SHADOW → ACTIVE
    min_shadow_sharpe: float = 0.3
    min_shadow_days: int = 21

    # ACTIVE → WATCHLIST (soft decay)
    watchlist_sharpe_drop: float = 0.30
    watchlist_winrate_drop: float = 0.08

    # ACTIVE/WATCHLIST → DEGRADED (hard decay)
    degraded_sharpe_drop: float = 0.50
    degraded_dd_excess: float = 1.5

    # DEGRADED → PAUSED
    pause_on_negative_sharpe: bool = True

    # PAUSED → RETIRED
    retire_after_paused_days: int = 30

    # RETIRED → ARCHIVED
    archive_after_retired_days: int = 90

    # Recovery (WATCHLIST → ACTIVE)
    recovery_sharpe_ratio: float = 0.80


# ── Transition result ─────────────────────────────────────────────────────────

@dataclass
class LifecycleEvent:
    strategy_id: str
    from_state: StrategyLifecycleState
    to_state: StrategyLifecycleState
    reason: str
    triggered_by: str = "system"
    occurred_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "reason": self.reason,
            "triggered_by": self.triggered_by,
            "occurred_at": self.occurred_at,
        }


# ── Manager ───────────────────────────────────────────────────────────────────

class AutonomousLifecycleManager:
    """
    Evaluates strategies and applies autonomous lifecycle transitions.

    Usage
    ─────
    mgr = AutonomousLifecycleManager()
    events = mgr.evaluate_all()
    """

    def __init__(self, thresholds: LifecycleThresholds | None = None) -> None:
        self.thresh = thresholds or LifecycleThresholds()

    def transition(
        self,
        strategy_id: str,
        to_state: StrategyLifecycleState,
        reason: str,
        triggered_by: str = "system",
        current_state: StrategyLifecycleState | str | None = None,
    ) -> LifecycleEvent | None:
        """Force a transition (with validation)."""
        if current_state is None:
            raw = database.get_lifecycle(strategy_id)
            current_state = raw.get("status", "candidate") if raw else "candidate"

        from_state = StrategyLifecycleState(current_state)
        to = StrategyLifecycleState(to_state)

        if from_state in _TERMINAL:
            logger.warning("Cannot transition %s from terminal state %s", strategy_id, from_state)
            return None
        if to not in _TRANSITIONS.get(from_state, set()):
            logger.warning("Invalid transition %s → %s for strategy %s", from_state, to, strategy_id)
            return None

        event = LifecycleEvent(
            strategy_id=strategy_id,
            from_state=from_state,
            to_state=to,
            reason=reason,
            triggered_by=triggered_by,
        )
        self._persist(event)
        return event

    def evaluate(
        self,
        strategy_id: str,
        live_metrics: dict,
        baseline_metrics: dict,
        days_in_state: int = 0,
        pipeline_score: float = 0.0,
        paper_metrics: dict | None = None,
        shadow_metrics: dict | None = None,
    ) -> LifecycleEvent | None:
        """Auto-evaluate a single strategy and transition if warranted."""
        raw = database.get_lifecycle(strategy_id)
        if not raw:
            return None

        state_str = raw.get("status", "candidate")
        try:
            state = StrategyLifecycleState(state_str)
        except ValueError:
            return None

        if state in _TERMINAL:
            return None

        to_state, reason = self._compute(
            state, live_metrics, baseline_metrics, days_in_state,
            pipeline_score, paper_metrics or {}, shadow_metrics or {},
        )
        if to_state is None or to_state == state:
            return None

        return self.transition(strategy_id, to_state, reason, current_state=state)

    def evaluate_all(self) -> list[LifecycleEvent]:
        """Evaluate all non-terminal strategies. Returns list of events."""
        events: list[LifecycleEvent] = []
        lifecycles = database.get_all_lifecycles()
        for lc in lifecycles:
            sid = lc.get("strategy_id", "")
            if not sid:
                continue
            state_str = lc.get("status", "candidate")
            if state_str in ("archived",):
                continue
            event = self.evaluate(
                strategy_id=sid,
                live_metrics=lc.get("live_metrics", {}),
                baseline_metrics=lc.get("metrics", {}),
                days_in_state=lc.get("days_in_state", 0),
                pipeline_score=float(lc.get("pipeline_score", 0) or 0),
                paper_metrics=lc.get("paper_metrics"),
                shadow_metrics=lc.get("shadow_metrics"),
            )
            if event:
                events.append(event)
        return events

    # ── Transition logic ───────────────────────────────────────────────────────

    def _compute(
        self,
        state: StrategyLifecycleState,
        live: dict,
        base: dict,
        days: int,
        pipeline_score: float,
        paper: dict,
        shadow: dict,
    ) -> tuple[StrategyLifecycleState | None, str]:
        t = self.thresh

        live_sharpe  = float(live.get("sharpe_ratio", 0) or 0)
        live_winrate = float(live.get("win_rate", 0) or 0)
        live_calmar  = float(live.get("calmar_ratio", 0) or 0)
        live_dd      = abs(float(live.get("max_drawdown_pct", 0) or 0))
        base_sharpe  = float(base.get("sharpe_ratio", 1) or 1)
        base_winrate = float(base.get("win_rate", 0.5) or 0.5)
        base_dd      = abs(float(base.get("max_drawdown_pct", 10) or 10))
        sharpe_ratio = live_sharpe / max(base_sharpe, 1e-9)
        winrate_drop = base_winrate - live_winrate

        if state == StrategyLifecycleState.CANDIDATE:
            if t.auto_validate:
                return StrategyLifecycleState.VALIDATING, "Auto-triggered by research loop"

        elif state == StrategyLifecycleState.VALIDATING:
            if pipeline_score >= t.min_pipeline_score:
                return StrategyLifecycleState.PAPER, f"Pipeline score {pipeline_score:.2f} ≥ {t.min_pipeline_score}"
            if pipeline_score > 0:  # score computed but below threshold
                return StrategyLifecycleState.RETIRED, f"Pipeline score {pipeline_score:.2f} < {t.min_pipeline_score}"

        elif state == StrategyLifecycleState.PAPER:
            paper_sharpe = float(paper.get("sharpe", 0) or 0)
            paper_days   = int(paper.get("days", 0) or 0)
            if paper_sharpe >= t.min_paper_sharpe and paper_days >= t.min_paper_days:
                return StrategyLifecycleState.SHADOW, f"Paper Sharpe={paper_sharpe:.2f}, days={paper_days}"

        elif state == StrategyLifecycleState.SHADOW:
            shadow_sharpe = float(shadow.get("sharpe", 0) or 0)
            shadow_days   = int(shadow.get("days", 0) or 0)
            if shadow_sharpe >= t.min_shadow_sharpe and shadow_days >= t.min_shadow_days:
                return StrategyLifecycleState.ACTIVE, f"Shadow Sharpe={shadow_sharpe:.2f}, days={shadow_days}"

        elif state == StrategyLifecycleState.ACTIVE:
            hard_decay = (
                sharpe_ratio < (1 - t.degraded_sharpe_drop)
                or (base_dd > 0 and live_dd / base_dd > t.degraded_dd_excess)
            )
            soft_decay = (
                sharpe_ratio < (1 - t.watchlist_sharpe_drop)
                or winrate_drop > t.watchlist_winrate_drop
            )
            if live_calmar < -0.5:
                return StrategyLifecycleState.DEGRADED, f"Severe negative Calmar={live_calmar:.2f}"
            if hard_decay:
                return StrategyLifecycleState.DEGRADED, f"Hard decay: Sharpe ratio={sharpe_ratio:.2f}"
            if soft_decay:
                return StrategyLifecycleState.WATCHLIST, f"Soft decay: Sharpe ratio={sharpe_ratio:.2f}"

        elif state == StrategyLifecycleState.WATCHLIST:
            if sharpe_ratio >= t.recovery_sharpe_ratio:
                return StrategyLifecycleState.ACTIVE, f"Recovery: Sharpe ratio={sharpe_ratio:.2f}"
            if sharpe_ratio < (1 - t.degraded_sharpe_drop):
                return StrategyLifecycleState.DEGRADED, f"Watchlist → degraded: {sharpe_ratio:.2f}"

        elif state == StrategyLifecycleState.DEGRADED:
            if t.pause_on_negative_sharpe and live_sharpe < 0:
                return StrategyLifecycleState.PAUSED, f"Negative Sharpe={live_sharpe:.2f}"

        elif state == StrategyLifecycleState.PAUSED:
            if days >= t.retire_after_paused_days:
                return StrategyLifecycleState.RETIRED, f"Paused {days}d ≥ limit {t.retire_after_paused_days}d"

        elif state == StrategyLifecycleState.RETIRED:
            if days >= t.archive_after_retired_days:
                return StrategyLifecycleState.ARCHIVED, f"Retired {days}d ≥ archive threshold"

        return None, ""

    def _persist(self, event: LifecycleEvent) -> None:
        try:
            database.log_lifecycle_transition(
                strategy_id=event.strategy_id,
                from_status=event.from_state.value,
                to_status=event.to_state.value,
                reason=event.reason,
            )
            database.upsert_lifecycle(event.strategy_id, status=event.to_state.value)
            logger.info("Lifecycle %s: %s → %s (%s)",
                        event.strategy_id, event.from_state, event.to_state, event.reason)
        except Exception as e:
            logger.warning("Failed to persist lifecycle event: %s", e)


# ── State display helpers ─────────────────────────────────────────────────────

STATE_COLORS = {
    StrategyLifecycleState.CANDIDATE:  "gray",
    StrategyLifecycleState.VALIDATING: "blue",
    StrategyLifecycleState.PAPER:      "purple",
    StrategyLifecycleState.SHADOW:     "cyan",
    StrategyLifecycleState.ACTIVE:     "emerald",
    StrategyLifecycleState.WATCHLIST:  "yellow",
    StrategyLifecycleState.DEGRADED:   "orange",
    StrategyLifecycleState.PAUSED:     "blue",
    StrategyLifecycleState.RETIRED:    "red",
    StrategyLifecycleState.ARCHIVED:   "gray",
}
