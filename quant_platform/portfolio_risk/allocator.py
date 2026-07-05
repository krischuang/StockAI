"""
Rule-based portfolio capital allocator (Phase 5.0).

Scores every IB_PAPER_ELIGIBLE/IB_PAPER_ACTIVE strategy using the *persisted*
outputs of Phase 4.9's profitability validation (after-cost performance,
walk-forward stability, overfitting risk) plus IBKR paper operational state
(reconciliation cleanliness, age, trade count) and recent lifecycle event
history, then converts scores into normalized capital weights capped by
portfolio-wide risk limits.

Deliberately reads ONLY database.get_latest_profitability_validation(...) —
never re-runs compute_after_cost_performance()/run_walk_forward()/
evaluate_overfitting_risk() itself. Those are expensive, and re-running them
here would silently diverge from what the profitability_validation pipeline
stage already decided, breaking the idempotency/consistency story (see
orchestrator.py's `portfolio_allocation_and_risk_check` step docstring for
the accepted one-cycle lag this implies).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..core import database
from ..core.timeutils import now_syd
from ..governance.lifecycle_manager import StrategyLifecycleState
from ..regime.detector import RegimeType
from ..regime.router import RegimeRouter
from ..strategy_discovery.definitions import StrategyStatus
from ..validation.overfitting import RISK_EXTREME, RISK_HIGH, RISK_LOW, RISK_MEDIUM
from .risk_limits import PortfolioRiskLimits

# Soft nudges, not hard gates — a strategy excluded by the current regime is
# still allocatable (regime detection is probabilistic, not a risk limit),
# just dampened. Hard risk constraints live in risk_limits.py, not here.
_REGIME_PRIMARY_MULTIPLIER = 1.15
_REGIME_SECONDARY_MULTIPLIER = 1.05
_REGIME_EXCLUDED_MULTIPLIER = 0.85


def _regime_multiplier(template: str, regime: RegimeType | None, router: RegimeRouter) -> float:
    """
    Matches a strategy_candidates.template (e.g. "RSI_MEAN_REVERSION") against
    the RegimeRouter's strategy-name lists (e.g. "rsi_mean_reversion") via
    case-insensitive substring matching in both directions — there's no
    formal registry mapping template IDs to canonical regime-router names,
    so this is deliberately approximate. Falls back to 1.0 (no adjustment)
    when nothing matches, which is the common case for templates the router
    doesn't have an opinion on.
    """
    if regime is None or not template:
        return 1.0
    name = template.lower()

    def _matches(candidates: list[str]) -> bool:
        return any(c in name or name in c for c in candidates)

    mapping = router.get_routing(regime)
    if _matches(mapping.excluded_strategies):
        return _REGIME_EXCLUDED_MULTIPLIER
    if _matches(mapping.primary_strategies):
        return _REGIME_PRIMARY_MULTIPLIER
    if _matches(mapping.secondary_strategies):
        return _REGIME_SECONDARY_MULTIPLIER
    return 1.0

_ZERO_ALLOCATION_LIFECYCLE_STATES = {
    StrategyLifecycleState.WATCHLIST.value,
    StrategyLifecycleState.DEGRADED.value,
    StrategyLifecycleState.PAUSED.value,
    StrategyLifecycleState.RETIRED.value,
    StrategyLifecycleState.ARCHIVED.value,
}
_ZERO_ALLOCATION_STRATEGY_STATUSES = {
    StrategyStatus.IB_PAPER_DEGRADED.value,
    StrategyStatus.IB_PAPER_PAUSED.value,
}

_OVERFITTING_MULTIPLIER = {RISK_LOW: 1.0, RISK_MEDIUM: 0.7, RISK_HIGH: 0.35, RISK_EXTREME: 0.0}

DEFAULT_ALLOCATION_WEIGHTS: dict = {
    "w_sharpe": 0.35,
    "w_return": 0.20,
    "w_drawdown": 0.20,
    "w_stability": 0.25,
    "age_ramp_full_days": 60,
    "age_ramp_floor": 0.1,
    "min_trades_for_full_confidence": 30,
    "trade_confidence_floor": 0.25,
    "reconciliation_full_credit_days": 10,
    "degradation_lookback_days": 14,
    "degradation_penalty_per_event": 0.1,
    "max_degradation_penalty": 0.5,
}

_DEGRADATION_EVENT_TYPES = (
    "PROFITABILITY_VALIDATION_FAILED", "IBKR_RECONCILIATION_FAILED", "flag_decay",
)


@dataclass
class AllocationResult:
    strategy_id: str
    trading_date: str
    recommended_capital: float = 0.0
    recommended_weight: float = 0.0
    max_position_notional: float = 0.0
    max_daily_order_notional: float = 0.0
    allocation_reason: list[str] = field(default_factory=list)
    allocation_risk_flags: list[str] = field(default_factory=list)
    composite_score: float = 0.0
    hard_zero: bool = False
    hard_zero_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "trading_date": self.trading_date,
            "recommended_capital": round(self.recommended_capital, 2),
            "recommended_weight": round(self.recommended_weight, 6),
            "max_position_notional": round(self.max_position_notional, 2),
            "max_daily_order_notional": round(self.max_daily_order_notional, 2),
            "allocation_reason": self.allocation_reason,
            "allocation_risk_flags": self.allocation_risk_flags,
            "composite_score": round(self.composite_score, 6),
            "hard_zero": self.hard_zero,
            "hard_zero_reason": self.hard_zero_reason,
        }


def _normalize(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def score_strategy(
    candidate: dict,
    lifecycle: dict | None,
    profitability: dict | None,
    ibkr_state: dict | None,
    recent_events: list[dict],
    now: datetime,
    weights: dict | None = None,
) -> tuple[float, list[str], list[str], bool, str]:
    """
    Pure scoring function (no DB I/O) — returns
    (composite_score, allocation_reason, allocation_risk_flags, hard_zero, hard_zero_reason).
    """
    w = {**DEFAULT_ALLOCATION_WEIGHTS, **(weights or {})}
    reasons: list[str] = []
    flags: list[str] = []
    strategy_id = candidate.get("id", "")

    # ── Hard-zero gates (first match wins for hard_zero_reason, but scoring
    #    still proceeds so allocation_reason stays informative). ────────────
    hard_zero = False
    hard_zero_reason = ""

    if profitability is None:
        hard_zero, hard_zero_reason = True, "no_profitability_validation"
        reasons.append("no profitability validation on record")
    elif not profitability.get("passed"):
        hard_zero, hard_zero_reason = True, "failed_profitability_validation"
        reasons.append("latest profitability validation failed")

    lifecycle_state = (lifecycle or {}).get("status")
    if not hard_zero and lifecycle_state in _ZERO_ALLOCATION_LIFECYCLE_STATES:
        hard_zero, hard_zero_reason = True, f"lifecycle_state={lifecycle_state}"
        reasons.append(f"lifecycle state is {lifecycle_state!r}")

    status = candidate.get("status")
    if not hard_zero and status in _ZERO_ALLOCATION_STRATEGY_STATUSES:
        hard_zero, hard_zero_reason = True, f"strategy_status={status}"
        reasons.append(f"strategy status is {status!r}")

    after_cost = (profitability or {}).get("after_cost_metrics") or {}
    walk_forward = (profitability or {}).get("walk_forward_metrics") or {}
    overfitting = (profitability or {}).get("overfitting_metrics") or {}
    overfitting_level = overfitting.get("overfitting_risk_level", RISK_LOW)

    if not hard_zero and overfitting_level == RISK_EXTREME:
        hard_zero, hard_zero_reason = True, "overfitting_extreme"
        reasons.append("overfitting risk level is EXTREME")

    # ── Composite score (still computed even if hard-zeroed, for transparency) ──
    sharpe = float(after_cost.get("after_cost_sharpe", 0) or 0)
    net_return = float(after_cost.get("net_return_after_costs", 0) or 0)
    max_dd = abs(float(after_cost.get("after_cost_max_drawdown", 0) or 0))
    stability = float(walk_forward.get("stability_score", 0) or 0)

    base = (
        w["w_sharpe"] * _normalize(sharpe, 0.0, 2.0)
        + w["w_return"] * _normalize(net_return, -0.05, 0.20)
        + w["w_drawdown"] * (1.0 - _normalize(max_dd, 0.0, 0.30))
        + w["w_stability"] * _clip(stability, 0.0, 1.0)
    )
    reasons.append(
        f"base_score={base:.3f} (sharpe={sharpe:.2f} return={net_return:.3f} "
        f"drawdown={max_dd:.3f} stability={stability:.2f})"
    )

    overfitting_mult = _OVERFITTING_MULTIPLIER.get(overfitting_level, 0.7)
    if overfitting_level in (RISK_MEDIUM, RISK_HIGH):
        flags.append(f"OVERFITTING_{overfitting_level}")
    reasons.append(f"overfitting_multiplier={overfitting_mult:.2f} ({overfitting_level})")

    ibkr_state = ibkr_state or {}
    clean_days = int(ibkr_state.get("ibkr_reconciliation_clean_days", 0) or 0)
    reconciliation_mult = _clip(clean_days / max(w["reconciliation_full_credit_days"], 1), 0.0, 1.0)
    if clean_days == 0:
        flags.append("NO_RECONCILIATION_HISTORY")
    reasons.append(f"reconciliation_multiplier={reconciliation_mult:.2f} (clean_days={clean_days})")

    age_days = int(ibkr_state.get("ibkr_paper_days", 0) or 0)
    age_ramp_mult = _clip(age_days / max(w["age_ramp_full_days"], 1), w["age_ramp_floor"], 1.0)
    if age_days < w["age_ramp_full_days"]:
        flags.append("NEW_STRATEGY")
    reasons.append(f"age_ramp_multiplier={age_ramp_mult:.2f} (age_days={age_days})")

    trade_count = int(after_cost.get("trade_count", 0) or ibkr_state.get("ibkr_paper_trades", 0) or 0)
    trade_confidence_mult = _clip(
        trade_count / max(w["min_trades_for_full_confidence"], 1), w["trade_confidence_floor"], 1.0,
    )
    if trade_count < w["min_trades_for_full_confidence"]:
        flags.append("LOW_TRADE_COUNT")
    reasons.append(f"trade_confidence_multiplier={trade_confidence_mult:.2f} (trades={trade_count})")

    lookback_cutoff = (now - timedelta(days=w["degradation_lookback_days"])).isoformat()
    recent_degradation_events = [
        e for e in recent_events
        if e.get("event_type") in _DEGRADATION_EVENT_TYPES and (e.get("created_at") or "") >= lookback_cutoff
    ]
    degradation_penalty = min(
        w["max_degradation_penalty"],
        w["degradation_penalty_per_event"] * len(recent_degradation_events),
    )
    if recent_degradation_events:
        flags.append("RECENT_DEGRADATION_EVENT")
    reasons.append(f"degradation_penalty={degradation_penalty:.2f} (events={len(recent_degradation_events)})")

    composite_score = max(
        0.0,
        base * overfitting_mult * reconciliation_mult * age_ramp_mult * trade_confidence_mult
        * (1.0 - degradation_penalty),
    )

    return composite_score, reasons, flags, hard_zero, hard_zero_reason


def _fetch_strategy_inputs(strategy_id: str, lookback_days: int) -> dict:
    candidate = database.get_strategy_candidate(strategy_id)
    lifecycle = database.get_lifecycle(strategy_id)
    profitability = database.get_latest_profitability_validation(strategy_id)
    ibkr_state = database.get_ibkr_paper_strategy_state(strategy_id)
    recent_events = database.get_candidate_events(strategy_id, limit=50)
    return {
        "candidate": candidate, "lifecycle": lifecycle, "profitability": profitability,
        "ibkr_state": ibkr_state, "recent_events": recent_events,
    }


def compute_allocations(
    strategy_ids: list[str],
    total_allocatable_capital: float,
    limits: PortfolioRiskLimits,
    trading_date: str,
    weights: dict | None = None,
    portfolio_halted: bool = False,
    halt_reason: str = "",
    regime: str | RegimeType | None = None,
) -> list[AllocationResult]:
    """
    Orchestrates fetch -> score -> regime nudge -> hard-zero gates -> weight
    normalization -> per-strategy cap with water-filling redistribution ->
    global gross cap.

    `regime`, when given, softly boosts strategies the current market regime
    favours and dampens ones it excludes (see _regime_multiplier) — it never
    hard-zeros a strategy on its own; regime detection is probabilistic,
    unlike the risk_limits.py caps which are hard constraints.
    """
    now = now_syd()
    results: list[AllocationResult] = []
    scored: list[tuple[str, float, list[str], list[str], bool, str]] = []
    regime_type = RegimeType(regime) if isinstance(regime, str) else regime
    regime_router = RegimeRouter()

    for sid in strategy_ids:
        inputs = _fetch_strategy_inputs(sid, 0)
        candidate = inputs["candidate"] or {"id": sid}
        score, reasons, flags, hard_zero, hard_zero_reason = score_strategy(
            candidate, inputs["lifecycle"], inputs["profitability"], inputs["ibkr_state"],
            inputs["recent_events"], now, weights,
        )
        if not hard_zero and regime_type is not None:
            multiplier = _regime_multiplier(candidate.get("template", ""), regime_type, regime_router)
            if multiplier != 1.0:
                score *= multiplier
                reasons.append(f"regime {regime_type.value} adjustment x{multiplier:.2f}")
        if portfolio_halted:
            hard_zero, hard_zero_reason = True, f"portfolio_circuit_breaker:{halt_reason}"
            reasons.append(f"portfolio circuit breaker tripped: {halt_reason}")
        scored.append((sid, score, reasons, flags, hard_zero, hard_zero_reason))

    survivors = [(sid, s, r, f) for sid, s, r, f, hz, _ in scored if not hz and s > 0]
    hard_zeroed = {sid: (r, f, hz_reason) for sid, s, r, f, hz, hz_reason in scored if hz or s <= 0}

    total_score = sum(s for _, s, _, _ in survivors)
    if survivors and total_score <= 0:
        # Defensive equal-weight fallback — shouldn't normally happen given
        # the age_ramp floor, but avoids a divide-by-zero if it ever does.
        equal_weight = 1.0 / len(survivors)
        weight_by_id = {sid: equal_weight for sid, _, _, _ in survivors}
        for sid, _, r, _ in survivors:
            r.append("equal_weight_fallback")
    else:
        weight_by_id = {sid: (s / total_score if total_score > 0 else 0.0) for sid, s, _, _ in survivors}

    # Cap by max_exposure_per_strategy_pct with water-filling redistribution.
    strategy_cap_weight = limits.max_exposure_per_strategy_pct
    capped_ids: set[str] = set()
    for _ in range(5):
        over_cap = [sid for sid, w_ in weight_by_id.items() if sid not in capped_ids and w_ > strategy_cap_weight + 1e-9]
        if not over_cap:
            break
        excess = sum(weight_by_id[sid] - strategy_cap_weight for sid in over_cap)
        for sid in over_cap:
            weight_by_id[sid] = strategy_cap_weight
            capped_ids.add(sid)
        redistribute_ids = [sid for sid in weight_by_id if sid not in capped_ids]
        redistribute_total = sum(weight_by_id[sid] for sid in redistribute_ids)
        if not redistribute_ids or redistribute_total <= 0:
            break
        for sid in redistribute_ids:
            weight_by_id[sid] += excess * (weight_by_id[sid] / redistribute_total)

    # Global gross-exposure scale-down.
    total_weight = sum(weight_by_id.values())
    if total_weight > limits.max_total_gross_exposure_pct + 1e-9:
        scale = limits.max_total_gross_exposure_pct / total_weight if total_weight > 0 else 0.0
        for sid in weight_by_id:
            weight_by_id[sid] *= scale

    reason_by_id = {sid: r for sid, _, r, _ in survivors}
    flags_by_id = {sid: f for sid, _, _, f in survivors}
    score_by_id = {sid: s for sid, s, _, _ in survivors}

    for sid in strategy_ids:
        if sid in hard_zeroed:
            reasons, flags, hz_reason = hard_zeroed[sid]
            results.append(AllocationResult(
                strategy_id=sid, trading_date=trading_date,
                recommended_capital=0.0, recommended_weight=0.0,
                max_position_notional=0.0, max_daily_order_notional=0.0,
                allocation_reason=reasons, allocation_risk_flags=flags,
                composite_score=0.0, hard_zero=True, hard_zero_reason=hz_reason,
            ))
            continue

        weight = weight_by_id.get(sid, 0.0)
        capital = weight * total_allocatable_capital
        symbol_cap_ratio = (
            limits.max_exposure_per_symbol_pct / strategy_cap_weight if strategy_cap_weight > 0 else 1.0
        )
        max_position_notional = min(capital, capital * symbol_cap_ratio) if symbol_cap_ratio < 1.0 else capital
        results.append(AllocationResult(
            strategy_id=sid, trading_date=trading_date,
            recommended_capital=capital, recommended_weight=weight,
            max_position_notional=max_position_notional, max_daily_order_notional=capital,
            allocation_reason=reason_by_id.get(sid, []), allocation_risk_flags=flags_by_id.get(sid, []),
            composite_score=score_by_id.get(sid, 0.0), hard_zero=False, hard_zero_reason="",
        ))

    return results
