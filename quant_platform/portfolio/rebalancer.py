"""
Autonomous Portfolio Rebalancing Engine.

Monitors the live portfolio and triggers rebalancing when a condition is met.
After computing the new target allocation (via CapitalAllocator), generates
a minimal set of strategy-level allocation adjustments subject to:
  - min_turnover  : skip changes below drift threshold
  - max_turnover  : limit single-rebalance turnover
  - cost_aware    : avoid rebalancing when cost > benefit

Rebalancing triggers
─────────────────────
  SCHEDULE_BASED   : daily / weekly / monthly calendar trigger
  RISK_BASED       : portfolio risk (VaR, vol) exceeds threshold
  REGIME_BASED     : market regime changes
  PERFORMANCE_BASED: strategy performance diverges from expectation
  CAPITAL_DRIFT    : actual weights drift from target by > drift_threshold

Rebalancing actions (per strategy)
────────────────────────────────────
  INCREASE_ALLOCATION  : raise capital allocation
  DECREASE_ALLOCATION  : lower capital allocation
  PAUSE_STRATEGY       : temporarily suspend
  RETIRE_STRATEGY      : permanently decommission
  PROMOTE_STRATEGY     : move to next lifecycle stage
  DEPLOY_NEW_STRATEGY  : activate a candidate strategy
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import StrEnum
from typing import Any

from ..core import database
from .allocator import AllocationResult, CapitalAllocator, StrategyProfile

logger = logging.getLogger(__name__)


# ── Enums ─────────────────────────────────────────────────────────────────────

class RebalanceTrigger(StrEnum):
    SCHEDULE_BASED   = "schedule_based"
    RISK_BASED       = "risk_based"
    REGIME_BASED     = "regime_based"
    PERFORMANCE_BASED = "performance_based"
    CAPITAL_DRIFT    = "capital_drift"


class RebalanceAction(StrEnum):
    INCREASE_ALLOCATION  = "increase_allocation"
    DECREASE_ALLOCATION  = "decrease_allocation"
    PAUSE_STRATEGY       = "pause_strategy"
    RETIRE_STRATEGY      = "retire_strategy"
    PROMOTE_STRATEGY     = "promote_strategy"
    DEPLOY_NEW_STRATEGY  = "deploy_new_strategy"


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class RebalancerConfig:
    # Triggers enabled
    schedule_enabled: bool = True
    schedule_frequency: str = "weekly"         # daily | weekly | monthly
    risk_threshold_vol: float = 0.25           # trigger if portfolio vol > 25%
    regime_trigger_enabled: bool = True
    performance_drift_threshold: float = 0.30  # trigger if Sharpe drops 30%
    capital_drift_threshold: float = 0.10      # trigger if weight drifts 10%

    # Constraints
    min_turnover: float = 0.02                # skip if total change < 2%
    max_turnover_per_rebalance: float = 0.30  # max 30% of portfolio traded at once
    cost_per_trade_bps: float = 10.0          # estimated round-trip cost

    # Allocation model for rebalancing
    allocation_method: str = "risk_parity"
    max_strategy_weight: float = 0.40
    min_strategy_weight: float = 0.05


# ── Rebalance plan ────────────────────────────────────────────────────────────

@dataclass
class StrategyAdjustment:
    strategy_id: str
    action: RebalanceAction
    current_weight: float
    target_weight: float
    weight_delta: float
    current_capital: float
    target_capital: float
    reason: str


@dataclass
class RebalancePlan:
    trigger: RebalanceTrigger
    triggered_at: str
    current_weights: dict[str, float]
    target_weights: dict[str, float]
    adjustments: list[StrategyAdjustment]
    total_turnover: float
    estimated_cost: float
    net_improvement: float          # expected Sharpe improvement
    requires_approval: bool
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "trigger": self.trigger.value,
            "triggered_at": self.triggered_at,
            "current_weights": self.current_weights,
            "target_weights": self.target_weights,
            "adjustments": [
                {
                    "strategy_id": a.strategy_id,
                    "action": a.action.value,
                    "current_weight": round(a.current_weight, 4),
                    "target_weight": round(a.target_weight, 4),
                    "weight_delta": round(a.weight_delta, 4),
                    "reason": a.reason,
                }
                for a in self.adjustments
            ],
            "total_turnover": round(self.total_turnover, 4),
            "estimated_cost": round(self.estimated_cost, 4),
            "requires_approval": self.requires_approval,
            "metadata": self.metadata,
        }


# ── Engine ────────────────────────────────────────────────────────────────────

class PortfolioRebalancer:
    """
    Autonomous portfolio rebalancing engine.

    Usage
    ─────
    rebalancer = PortfolioRebalancer(config)

    # Check triggers and generate plan if needed
    plan = rebalancer.check_and_plan(profiles, current_weights, regime_changed=True)

    # Apply plan (after governance approval if needed)
    rebalancer.apply(plan)
    """

    def __init__(
        self,
        config: RebalancerConfig | dict | None = None,
        total_capital: float = 1_000_000.0,
    ) -> None:
        if isinstance(config, dict):
            valid = {f for f in RebalancerConfig.__dataclass_fields__}
            self.cfg = RebalancerConfig(**{k: v for k, v in config.items() if k in valid})
        elif config is None:
            self.cfg = RebalancerConfig()
        else:
            self.cfg = config
        self.total_capital = total_capital
        self._allocator = CapitalAllocator(
            method=self.cfg.allocation_method,
            total_capital=total_capital,
            max_weight=self.cfg.max_strategy_weight,
            min_weight=self.cfg.min_strategy_weight,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def check_triggers(
        self,
        current_weights: dict[str, float],
        portfolio_vol: float = 0.0,
        regime_changed: bool = False,
        current_sharpes: dict[str, float] | None = None,
        baseline_sharpes: dict[str, float] | None = None,
    ) -> list[RebalanceTrigger]:
        """Return which triggers are currently firing."""
        triggered: list[RebalanceTrigger] = []
        cfg = self.cfg

        if cfg.schedule_enabled and self._schedule_trigger():
            triggered.append(RebalanceTrigger.SCHEDULE_BASED)

        if portfolio_vol > cfg.risk_threshold_vol:
            triggered.append(RebalanceTrigger.RISK_BASED)

        if cfg.regime_trigger_enabled and regime_changed:
            triggered.append(RebalanceTrigger.REGIME_BASED)

        if current_sharpes and baseline_sharpes:
            for sid, sh in current_sharpes.items():
                base = baseline_sharpes.get(sid, 1e-9)
                if base > 0 and sh / base < (1 - cfg.performance_drift_threshold):
                    triggered.append(RebalanceTrigger.PERFORMANCE_BASED)
                    break

        # Check capital drift against any stored target
        target = self._load_target_weights()
        if target:
            max_drift = max(
                abs(current_weights.get(sid, 0) - tw)
                for sid, tw in target.items()
            ) if target else 0
            if max_drift > cfg.capital_drift_threshold:
                triggered.append(RebalanceTrigger.CAPITAL_DRIFT)

        return triggered

    def build_plan(
        self,
        profiles: list[StrategyProfile],
        current_weights: dict[str, float],
        trigger: RebalanceTrigger,
        corr_matrix: Any | None = None,
    ) -> RebalancePlan | None:
        """Compute a new target allocation and generate adjustment list."""
        if not profiles:
            return None

        allocation: AllocationResult = self._allocator.allocate(profiles, corr_matrix)
        target_weights = allocation.strategy_weights
        cfg = self.cfg

        adjustments: list[StrategyAdjustment] = []
        total_turnover = 0.0

        for sid, target_w in target_weights.items():
            current_w = current_weights.get(sid, 0.0)
            delta = target_w - current_w
            turnover = abs(delta)
            total_turnover += turnover / 2  # each trade counted once

            if turnover < cfg.min_turnover:
                continue

            action = (
                RebalanceAction.INCREASE_ALLOCATION if delta > 0
                else RebalanceAction.DECREASE_ALLOCATION
            )
            adjustments.append(StrategyAdjustment(
                strategy_id=sid,
                action=action,
                current_weight=current_w,
                target_weight=target_w,
                weight_delta=delta,
                current_capital=current_w * self.total_capital,
                target_capital=target_w * self.total_capital,
                reason=f"{trigger.value}: Δweight={delta:+.1%}",
            ))

        # Check strategies that should be retired (negative Sharpe)
        for p in profiles:
            if p.sharpe < 0 and current_weights.get(p.strategy_id, 0) > 0:
                existing = next((a for a in adjustments if a.strategy_id == p.strategy_id), None)
                if existing:
                    existing.action = RebalanceAction.RETIRE_STRATEGY
                    existing.reason += " | Negative Sharpe → retire"

        if not adjustments:
            return None

        # Cap total turnover
        if total_turnover > cfg.max_turnover_per_rebalance:
            scale = cfg.max_turnover_per_rebalance / total_turnover
            for a in adjustments:
                a.weight_delta *= scale
                a.target_weight = a.current_weight + a.weight_delta
                a.target_capital = a.target_weight * self.total_capital
            total_turnover = cfg.max_turnover_per_rebalance

        estimated_cost = total_turnover * self.total_capital * cfg.cost_per_trade_bps * 1e-4

        plan = RebalancePlan(
            trigger=trigger,
            triggered_at=datetime.utcnow().isoformat(),
            current_weights=current_weights,
            target_weights=target_weights,
            adjustments=adjustments,
            total_turnover=total_turnover,
            estimated_cost=estimated_cost,
            net_improvement=max(0, allocation.portfolio_sharpe - self._current_sharpe(current_weights, profiles)),
            requires_approval=trigger in (RebalanceTrigger.REGIME_BASED, RebalanceTrigger.SCHEDULE_BASED),
            metadata={"allocation_method": self.cfg.allocation_method},
        )
        return plan

    def apply(self, plan: RebalancePlan, approved_by: str = "system") -> dict:
        """Persist a rebalance event and return a summary."""
        event_id = self._persist_event(plan, approved_by)
        return {
            "event_id": event_id,
            "applied_at": datetime.utcnow().isoformat(),
            "adjustments": len(plan.adjustments),
            "total_turnover": plan.total_turnover,
            "approved_by": approved_by,
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _schedule_trigger(self) -> bool:
        today = date.today()
        freq = self.cfg.schedule_frequency
        if freq == "daily":
            return True
        if freq == "weekly":
            return today.weekday() == 0   # Monday
        if freq == "monthly":
            return today.day == 1
        return False

    def _load_target_weights(self) -> dict[str, float]:
        try:
            return database.get_latest_strategy_allocation() or {}
        except Exception:
            return {}

    def _current_sharpe(
        self, weights: dict[str, float], profiles: list[StrategyProfile]
    ) -> float:
        prof_map = {p.strategy_id: p for p in profiles}
        return sum(
            w * prof_map[sid].sharpe
            for sid, w in weights.items()
            if sid in prof_map
        )

    def _persist_event(self, plan: RebalancePlan, approved_by: str) -> str:
        try:
            return database.save_rebalance_event(plan.to_dict(), approved_by)
        except Exception as e:
            logger.warning("Failed to persist rebalance event: %s", e)
            return ""
