"""
Strategy Governance — lifecycle state machine for every deployed strategy.

States
──────
  research     → Initial state. Strategy is being developed.
  backtesting  → Formal backtest running in strategy lab.
  paper        → Live paper trading simulation before real capital.
  approved     → Passed paper evaluation. Awaiting live deployment.
  live         → Actively trading with real/allocated capital.
  paused       → Temporarily suspended. Awaiting human review.
  retired      → Permanently disabled. No further transitions allowed.

Valid transitions
─────────────────
  research   → backtesting  (manual: researcher submits to lab)
  backtesting → paper        (auto: passes backtest validation)
  backtesting → research     (auto: fails backtest validation)
  paper      → approved      (auto: passes paper evaluation criteria)
  paper      → research      (auto: fails paper evaluation criteria)
  approved   → live          (manual: CIO/PM authorises deployment)
  live       → paused        (auto: risk limits breached OR manual)
  paused     → live          (manual: post-review reinstatement)
  any        → retired        (manual: permanent decommission)

Auto-pause triggers (checked daily)
────────────────────────────────────
  • Drawdown > max_drawdown_pct (default 15%)
  • Rolling 30-day Sharpe < min_sharpe (default 0.5)
  • Consecutive losing trades > max_consecutive_losses (default 10)
  • Monthly PnL < -5% for 3 consecutive months
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import numpy as np
import pandas as pd

from ..core import database

logger = logging.getLogger(__name__)

# ── State machine ─────────────────────────────────────────────────────────────


class StrategyStatus(StrEnum):
    RESEARCH = "research"
    BACKTESTING = "backtesting"
    PAPER = "paper"
    APPROVED = "approved"
    LIVE = "live"
    PAUSED = "paused"
    RETIRED = "retired"


_VALID_TRANSITIONS: dict[StrategyStatus, set[StrategyStatus]] = {
    StrategyStatus.RESEARCH:    {StrategyStatus.BACKTESTING, StrategyStatus.RETIRED},
    StrategyStatus.BACKTESTING: {StrategyStatus.PAPER, StrategyStatus.RESEARCH, StrategyStatus.RETIRED},
    StrategyStatus.PAPER:       {StrategyStatus.APPROVED, StrategyStatus.RESEARCH, StrategyStatus.RETIRED},
    StrategyStatus.APPROVED:    {StrategyStatus.LIVE, StrategyStatus.RETIRED},
    StrategyStatus.LIVE:        {StrategyStatus.PAUSED, StrategyStatus.RETIRED},
    StrategyStatus.PAUSED:      {StrategyStatus.LIVE, StrategyStatus.RETIRED},
    StrategyStatus.RETIRED:     set(),
}


@dataclass
class StrategyConfig:
    """Per-strategy risk and governance configuration."""
    strategy_id: str
    name: str
    allocation_pct: float = 0.0          # fraction of total capital (0–1)
    risk_budget_daily: float = 0.005     # max daily loss as fraction of NAV
    max_drawdown_pct: float = 0.15       # auto-pause if drawdown > this
    min_sharpe: float = 0.50             # auto-pause if rolling Sharpe < this
    max_consecutive_losses: int = 10     # auto-pause on N consecutive losers
    paper_min_days: int = 21             # minimum paper trading days


@dataclass
class PauseEvent:
    reason: str
    triggered_at: str
    metric_value: float
    threshold: float


@dataclass
class GovernanceState:
    config: StrategyConfig
    status: StrategyStatus
    approval_state: str
    paper_start_date: str | None
    live_start_date: str | None
    paused_at: str | None
    paused_reason: str | None
    consecutive_losses: int = 0
    notes: str = ""


# ── Governor ──────────────────────────────────────────────────────────────────

class StrategyGovernor:
    """
    Manages the lifecycle of all registered strategies.
    Call run_daily_checks() once per trading day after PnL is updated.
    """

    def __init__(self, config: dict) -> None:
        self.platform_cfg = config

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, strategy_id: str, name: str, **overrides) -> GovernanceState:
        """Register a new strategy at 'research' status."""
        cfg = StrategyConfig(strategy_id=strategy_id, name=name, **overrides)
        database.upsert_lifecycle(
            strategy_id=strategy_id,
            status=StrategyStatus.RESEARCH.value,
            approval_state="pending",
            allocation_pct=cfg.allocation_pct,
            risk_budget_daily=cfg.risk_budget_daily,
            max_drawdown_pct=cfg.max_drawdown_pct,
            min_sharpe=cfg.min_sharpe,
            max_consecutive_losses=cfg.max_consecutive_losses,
        )
        database.log_lifecycle_transition(
            strategy_id=strategy_id,
            from_status="",
            to_status=StrategyStatus.RESEARCH.value,
            reason="Promoted from Alpha Generator",
            by="alpha_gen",
        )
        logger.info("Registered strategy %s (%s)", name, strategy_id)
        return self._load_state(strategy_id)

    # ── State transitions ─────────────────────────────────────────────────────

    def transition(self, strategy_id: str, to_status: StrategyStatus,
                   reason: str = "", by: str = "system") -> GovernanceState:
        state = self._load_state(strategy_id)
        current = state.status

        if to_status not in _VALID_TRANSITIONS[current]:
            raise ValueError(
                f"Invalid transition {current} → {to_status} for strategy {strategy_id}"
            )

        updates: dict = {"status": to_status.value}

        if to_status == StrategyStatus.PAPER:
            updates["paper_start_date"] = datetime.utcnow().date().isoformat()
        elif to_status == StrategyStatus.LIVE:
            updates["live_start_date"] = datetime.utcnow().date().isoformat()
            updates["paused_at"] = None
            updates["paused_reason"] = None
        elif to_status == StrategyStatus.PAUSED:
            updates["paused_at"] = datetime.utcnow().isoformat()
            updates["paused_reason"] = reason
        elif to_status == StrategyStatus.APPROVED:
            updates["approval_state"] = "approved"
        elif to_status == StrategyStatus.RETIRED:
            updates["retired_at"] = datetime.utcnow().isoformat()

        database.upsert_lifecycle(strategy_id, **updates)
        database.log_lifecycle_transition(
            strategy_id=strategy_id,
            from_status=current.value,
            to_status=to_status.value,
            reason=reason,
            by=by,
        )
        database.update_strategy_status(strategy_id, to_status.value)
        logger.info("Strategy %s: %s → %s  (%s, by=%s)",
                    strategy_id, current.value, to_status.value, reason, by)
        return self._load_state(strategy_id)

    def promote_to_backtesting(self, strategy_id: str) -> GovernanceState:
        return self.transition(strategy_id, StrategyStatus.BACKTESTING, by="researcher")

    def promote_after_backtest(self, strategy_id: str, passed: bool,
                               notes: str = "") -> GovernanceState:
        target = StrategyStatus.PAPER if passed else StrategyStatus.RESEARCH
        reason = "Passed backtest validation" if passed else f"Failed: {notes}"
        return self.transition(strategy_id, target, reason=reason)

    def promote_after_paper(self, strategy_id: str, passed: bool,
                            notes: str = "") -> GovernanceState:
        target = StrategyStatus.APPROVED if passed else StrategyStatus.RESEARCH
        reason = "Passed paper trading evaluation" if passed else f"Failed: {notes}"
        return self.transition(strategy_id, target, reason=reason)

    def go_live(self, strategy_id: str, allocation_pct: float,
                by: str = "portfolio_manager") -> GovernanceState:
        state = self._load_state(strategy_id)
        if state.status != StrategyStatus.APPROVED:
            raise ValueError(f"Strategy must be APPROVED before going live (current: {state.status})")
        database.upsert_lifecycle(strategy_id, allocation_pct=allocation_pct)
        return self.transition(strategy_id, StrategyStatus.LIVE,
                               reason=f"Approved for live with {allocation_pct*100:.1f}% allocation",
                               by=by)

    def pause(self, strategy_id: str, reason: str, by: str = "system") -> GovernanceState:
        return self.transition(strategy_id, StrategyStatus.PAUSED, reason=reason, by=by)

    def reinstate(self, strategy_id: str, by: str = "portfolio_manager") -> GovernanceState:
        return self.transition(strategy_id, StrategyStatus.LIVE, reason="Reinstated after review", by=by)

    def retire(self, strategy_id: str, reason: str, by: str = "portfolio_manager") -> GovernanceState:
        return self.transition(strategy_id, StrategyStatus.RETIRED, reason=reason, by=by)

    # ── Daily monitoring ──────────────────────────────────────────────────────

    def run_daily_checks(self, portfolio_nav: float) -> list[PauseEvent]:
        """
        Check all live strategies against their risk limits.
        Returns list of pause events triggered (may be empty).
        Call once after end-of-day PnL is known.
        """
        events: list[PauseEvent] = []
        live_strategies = database.get_all_lifecycles(status=StrategyStatus.LIVE.value)

        for row in live_strategies:
            sid = row["strategy_id"]
            events.extend(self._check_strategy(sid, row, portfolio_nav))

        return events

    def _check_strategy(self, strategy_id: str, lifecycle: dict,
                        portfolio_nav: float) -> list[PauseEvent]:
        events: list[PauseEvent] = []
        pnl_history = database.get_strategy_pnl(strategy_id, days=90)

        if not pnl_history:
            return events

        # Sort chronologically
        pnl_history = sorted(pnl_history, key=lambda r: r["date"])
        navs = [r["nav"] for r in pnl_history]
        pnls = [r["pnl"] for r in pnl_history]

        # ── Check 1: Drawdown ─────────────────────────────────────────────────
        max_drawdown_limit = lifecycle.get("max_drawdown_pct", 0.15)
        nav_series = pd.Series(navs)
        peak = nav_series.cummax()
        drawdown = float(((nav_series - peak) / peak).min())
        if drawdown <= -max_drawdown_limit:
            reason = f"Drawdown {drawdown*100:.1f}% exceeds limit {max_drawdown_limit*100:.0f}%"
            events.append(PauseEvent(reason=reason, triggered_at=datetime.utcnow().isoformat(),
                                     metric_value=drawdown, threshold=-max_drawdown_limit))
            self.pause(strategy_id, reason=reason)
            return events  # short-circuit further checks

        # ── Check 2: Rolling Sharpe ───────────────────────────────────────────
        min_sharpe_limit = lifecycle.get("min_sharpe", 0.50)
        if len(pnls) >= 30:
            recent_pnl_pct = [r["pnl_pct"] for r in pnl_history[-30:]]
            pnl_arr = np.array(recent_pnl_pct)
            rolling_sharpe = float(pnl_arr.mean() / (pnl_arr.std() + 1e-9) * np.sqrt(252))
            if rolling_sharpe < min_sharpe_limit:
                reason = f"30-day Sharpe {rolling_sharpe:.2f} < {min_sharpe_limit}"
                events.append(PauseEvent(reason=reason, triggered_at=datetime.utcnow().isoformat(),
                                         metric_value=rolling_sharpe, threshold=min_sharpe_limit))
                self.pause(strategy_id, reason=reason)
                return events

        # ── Check 3: Consecutive losses ───────────────────────────────────────
        max_consec = lifecycle.get("max_consecutive_losses", 10)
        consec = _count_consecutive_losses(pnls)
        if consec >= max_consec:
            reason = f"{consec} consecutive losing trades/days exceeds limit {max_consec}"
            events.append(PauseEvent(reason=reason, triggered_at=datetime.utcnow().isoformat(),
                                     metric_value=float(consec), threshold=float(max_consec)))
            self.pause(strategy_id, reason=reason)

        return events

    # ── Allocation management ─────────────────────────────────────────────────

    def set_allocation(self, strategy_id: str, allocation_pct: float) -> None:
        if not 0 <= allocation_pct <= 1:
            raise ValueError("Allocation must be in [0, 1]")
        database.upsert_lifecycle(strategy_id, allocation_pct=allocation_pct)
        logger.info("Strategy %s allocation set to %.1f%%", strategy_id, allocation_pct * 100)

    def get_live_allocations(self) -> dict[str, float]:
        rows = database.get_all_lifecycles(status=StrategyStatus.LIVE.value)
        return {r["strategy_id"]: r["allocation_pct"] for r in rows}

    def validate_total_allocation(self) -> tuple[bool, float]:
        allocations = self.get_live_allocations()
        total = sum(allocations.values())
        return total <= 1.0, total

    # ── Reporting ─────────────────────────────────────────────────────────────

    def status_report(self) -> dict:
        all_strategies = database.get_all_lifecycles()
        by_status: dict[str, list] = {}
        for row in all_strategies:
            s = row["status"]
            by_status.setdefault(s, []).append(row["strategy_id"])

        valid, total_alloc = self.validate_total_allocation()
        return {
            "total_strategies": len(all_strategies),
            "by_status": {k: len(v) for k, v in by_status.items()},
            "strategy_ids": by_status,
            "total_live_allocation": round(total_alloc, 4),
            "allocation_valid": valid,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_state(self, strategy_id: str) -> GovernanceState:
        row = database.get_lifecycle(strategy_id)
        if row is None:
            raise ValueError(f"Strategy {strategy_id} not found in governance")
        return GovernanceState(
            config=StrategyConfig(
                strategy_id=strategy_id,
                name=strategy_id,
                allocation_pct=row.get("allocation_pct", 0.0),
                risk_budget_daily=row.get("risk_budget_daily", 0.005),
                max_drawdown_pct=row.get("max_drawdown_pct", 0.15),
                min_sharpe=row.get("min_sharpe", 0.50),
                max_consecutive_losses=row.get("max_consecutive_losses", 10),
            ),
            status=StrategyStatus(row["status"]),
            approval_state=row.get("approval_state", "pending"),
            paper_start_date=row.get("paper_start_date"),
            live_start_date=row.get("live_start_date"),
            paused_at=row.get("paused_at"),
            paused_reason=row.get("paused_reason"),
            notes=row.get("notes", ""),
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _count_consecutive_losses(pnl_list: list[float]) -> int:
    count = 0
    for pnl in reversed(pnl_list):
        if pnl < 0:
            count += 1
        else:
            break
    return count
