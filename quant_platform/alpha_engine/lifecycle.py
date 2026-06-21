"""
Alpha Lifecycle State Machine.

States
──────
  ACTIVE      — performing as expected, generating signals
  WATCHLIST   — Sharpe or win rate softly declining; monitored closely
  DEGRADED    — clear decay detected; signals generated but flagged
  PAUSED      — suspended from signal generation; under investigation
  RETIRED     — permanently decommissioned

Transitions
───────────
  ACTIVE     → WATCHLIST  : soft decay signal (1 indicator triggered)
  ACTIVE     → DEGRADED   : hard decay (2+ indicators or severe single)
  WATCHLIST  → ACTIVE     : recovery over configurable window
  WATCHLIST  → DEGRADED   : continued decay
  DEGRADED   → PAUSED     : operator decision or auto-pause threshold
  DEGRADED   → RETIRED    : auto-retire after configurable paused days
  PAUSED     → ACTIVE     : manual reactivation
  PAUSED     → RETIRED    : operator decision
  any        → RETIRED    : calmar < 0 for extended period
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from ..core import database

logger = logging.getLogger(__name__)


# ── State enum ────────────────────────────────────────────────────────────────

class AlphaLifecycleState(StrEnum):
    ACTIVE     = "active"
    WATCHLIST  = "watchlist"
    DEGRADED   = "degraded"
    PAUSED     = "paused"
    RETIRED    = "retired"


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class LifecycleConfig:
    # Watchlist triggers (soft)
    watchlist_sharpe_drop: float = 0.30       # drop by 30% of baseline
    watchlist_winrate_drop: float = 0.08      # absolute drop (e.g. 0.55 → 0.47)

    # Degraded triggers (hard)
    degraded_sharpe_drop: float = 0.50        # drop by 50% of baseline
    degraded_drawdown_excess: float = 1.5     # observed DD / backtest DD

    # Auto-retire
    retire_after_paused_days: int = 30
    retire_on_negative_calmar: bool = True

    # Recovery
    recovery_window_days: int = 10
    recovery_min_sharpe_ratio: float = 0.80   # vs baseline


# ── Transition result ─────────────────────────────────────────────────────────

@dataclass
class LifecycleTransition:
    alpha_id: str
    from_state: AlphaLifecycleState
    to_state: AlphaLifecycleState
    reason: str
    triggered_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ── Manager ───────────────────────────────────────────────────────────────────

class LifecycleManager:
    """
    Evaluates decay signals and applies state transitions.

    Usage
    ─────
    mgr = LifecycleManager()
    transition = mgr.evaluate(alpha_id, current_state, live_metrics, baseline_metrics)
    if transition:
        # new state has been persisted; act on transition.to_state
    """

    def __init__(self, config: LifecycleConfig | None = None) -> None:
        self.cfg = config or LifecycleConfig()

    def evaluate(
        self,
        alpha_id: str,
        current_state: AlphaLifecycleState | str,
        live_metrics: dict,
        baseline_metrics: dict,
        days_in_state: int = 0,
    ) -> LifecycleTransition | None:
        """
        Evaluate an alpha and maybe transition it.

        Parameters
        ──────────
        alpha_id         : unique identifier
        current_state    : current AlphaLifecycleState
        live_metrics     : recent rolling metrics (sharpe, win_rate, calmar, max_drawdown_pct)
        baseline_metrics : original backtest metrics to compare against
        days_in_state    : how many days the alpha has been in current_state

        Returns a LifecycleTransition if the state changes, else None.
        """
        state = AlphaLifecycleState(current_state)
        if state == AlphaLifecycleState.RETIRED:
            return None

        transition = self._compute_transition(
            state, live_metrics, baseline_metrics, days_in_state
        )
        if transition is None or transition.to_state == state:
            return None

        self._persist(transition)
        logger.info(
            "Alpha %s: %s → %s (%s)",
            alpha_id, state.value, transition.to_state.value, transition.reason,
        )
        return transition

    def bulk_evaluate(self, alphas: list[dict]) -> list[LifecycleTransition]:
        """
        Evaluate a list of alpha dicts, each containing:
          id, status, live_metrics (dict), baseline_metrics (dict), days_in_state (int)
        """
        transitions = []
        for alpha in alphas:
            t = self.evaluate(
                alpha_id=alpha["id"],
                current_state=alpha.get("status", "active"),
                live_metrics=alpha.get("live_metrics", {}),
                baseline_metrics=alpha.get("baseline_metrics", {}),
                days_in_state=alpha.get("days_in_state", 0),
            )
            if t:
                transitions.append(t)
        return transitions

    # ── Transition logic ───────────────────────────────────────────────────────

    def _compute_transition(
        self,
        state: AlphaLifecycleState,
        live: dict,
        base: dict,
        days: int,
    ) -> LifecycleTransition | None:
        cfg = self.cfg

        live_sharpe  = float(live.get("sharpe_ratio", 0) or 0)
        live_winrate = float(live.get("win_rate", 0) or 0)
        live_calmar  = float(live.get("calmar_ratio", 0) or 0)
        live_dd      = abs(float(live.get("max_drawdown_pct", 0) or 0))
        base_sharpe  = float(base.get("sharpe_ratio", 1) or 1)
        base_winrate = float(base.get("win_rate", 0.5) or 0.5)
        base_dd      = abs(float(base.get("max_drawdown_pct", 10) or 10))

        sharpe_ratio = live_sharpe / max(base_sharpe, 1e-9)
        winrate_drop = base_winrate - live_winrate
        dd_excess    = live_dd / max(base_dd, 1e-9)

        # ── Auto-retire conditions (apply from any state) ──────────────────────
        if cfg.retire_on_negative_calmar and live_calmar < -0.5:
            return self._transition(state, AlphaLifecycleState.RETIRED,
                                    f"Calmar {live_calmar:.2f} severely negative")

        # ── ACTIVE ────────────────────────────────────────────────────────────
        if state == AlphaLifecycleState.ACTIVE:
            hard_decay = (
                sharpe_ratio < (1 - cfg.degraded_sharpe_drop)
                or dd_excess > cfg.degraded_drawdown_excess
            )
            soft_decay = (
                sharpe_ratio < (1 - cfg.watchlist_sharpe_drop)
                or winrate_drop > cfg.watchlist_winrate_drop
            )
            if hard_decay:
                return self._transition(state, AlphaLifecycleState.DEGRADED,
                                        f"Hard decay: Sharpe ratio={sharpe_ratio:.2f}, DD excess={dd_excess:.1f}x")
            if soft_decay:
                return self._transition(state, AlphaLifecycleState.WATCHLIST,
                                        f"Soft decay: Sharpe ratio={sharpe_ratio:.2f}, win-rate drop={winrate_drop:.2%}")

        # ── WATCHLIST ──────────────────────────────────────────────────────────
        elif state == AlphaLifecycleState.WATCHLIST:
            if sharpe_ratio >= cfg.recovery_min_sharpe_ratio and winrate_drop <= 0.02:
                return self._transition(state, AlphaLifecycleState.ACTIVE,
                                        f"Recovered: Sharpe ratio={sharpe_ratio:.2f}")
            if sharpe_ratio < (1 - cfg.degraded_sharpe_drop):
                return self._transition(state, AlphaLifecycleState.DEGRADED,
                                        f"Continued decay from watchlist: Sharpe ratio={sharpe_ratio:.2f}")

        # ── DEGRADED ──────────────────────────────────────────────────────────
        elif state == AlphaLifecycleState.DEGRADED:
            if live_sharpe < 0 or live_calmar < 0:
                return self._transition(state, AlphaLifecycleState.PAUSED,
                                        f"Negative alpha: Sharpe={live_sharpe:.2f}, Calmar={live_calmar:.2f}")

        # ── PAUSED ────────────────────────────────────────────────────────────
        elif state == AlphaLifecycleState.PAUSED:
            if days >= cfg.retire_after_paused_days:
                return self._transition(state, AlphaLifecycleState.RETIRED,
                                        f"Paused for {days} days ≥ limit {cfg.retire_after_paused_days}")

        return None

    @staticmethod
    def _transition(
        from_: AlphaLifecycleState,
        to: AlphaLifecycleState,
        reason: str,
    ) -> LifecycleTransition:
        return LifecycleTransition(
            alpha_id="",       # filled by evaluate() caller
            from_state=from_,
            to_state=to,
            reason=reason,
        )

    def _persist(self, t: LifecycleTransition) -> None:
        try:
            database.log_lifecycle_transition(
                strategy_id=t.alpha_id,
                from_status=t.from_state.value,
                to_status=t.to_state.value,
                reason=t.reason,
            )
            database.update_alpha_status(t.alpha_id, t.to_state.value)
        except Exception as e:
            logger.warning("Failed to persist lifecycle transition for %s: %s", t.alpha_id, e)


# ── Convenience ───────────────────────────────────────────────────────────────

STATE_BADGE_COLORS: dict[str, str] = {
    AlphaLifecycleState.ACTIVE:    "emerald",
    AlphaLifecycleState.WATCHLIST: "yellow",
    AlphaLifecycleState.DEGRADED:  "orange",
    AlphaLifecycleState.PAUSED:    "blue",
    AlphaLifecycleState.RETIRED:   "gray",
}
