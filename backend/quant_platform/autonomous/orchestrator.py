"""
Phase 4 — Rule-Based Autonomous Quant Pipeline Orchestrator.

Runs the full daily research-to-paper-trading pipeline using deterministic,
rule-based logic only.  No WorkerAI, no AI recommendations, no live trading.

Pipeline steps
──────────────
   1. scanner                    — rank universe symbols (soft-fail)
   2. strategy_discovery         — generate + backtest new strategy candidates
   3. candidate_selection        — rank and filter top candidates
   4. suspicion_scoring          — score each candidate for signs of overfitting
   5. paper_session_creation     — auto-promote qualified candidates to paper trading
   6. paper_trading_step         — run one forward step for every ACTIVE session
   7. paper_performance_gate     — evaluate paper sessions for shadow-mode eligibility
   8. shadow_session_creation    — auto-promote paper-gate winners to shadow mode
   9. shadow_trading_step        — run one forward step for every active shadow session
  10. shadow_decay_check         — flag materially-degraded shadow sessions before readiness
  11. ibkr_paper_eligibility_check — gate healthy shadow strategies onto the IBKR paper account
  12. ibkr_paper_order_generation  — generate + persist decision records for eligible strategies
  13. ibkr_paper_order_submission  — submit generated decisions via ExecutionService + IBKRPaperBrokerAdapter
  14. ibkr_paper_sync              — refresh orders/positions/account state from the IBKR gateway
  15. ibkr_reconciliation          — compare internal expected vs IBKR actual state
  16. ibkr_paper_performance_gate  — promote/pause based on verified IBKR paper performance
  17. profitability_validation   — after-cost + walk-forward + overfitting gate (Phase 4.9)
  18. live_readiness_evaluation  — run the 14-stage LiveReadinessPipeline per shadow strategy
  19. lifecycle_transition       — apply AutonomousLifecycleManager transitions
  20. decay_check                — flag degrading paper sessions
  21. report_generation          — persist daily report + recommendations

Profitability validation (Phase 4.9)
──────────────────────────────────────
Runs right before live_readiness_evaluation and answers a stricter question
than any earlier gate: after realistic commissions/spread/slippage, across
multiple rolling backtest windows (not one lucky OOS split), and after
discounting for overfitting/data-mining risk, does this strategy still have
a positive edge? See analytics/after_cost_performance.py,
validation/walk_forward.py, and validation/overfitting.py for the three
sub-engines this step combines. A strategy that fails is never blocked
silently — PROFITABILITY_VALIDATION_FAILED is recorded with reasons, and
live_readiness_evaluation additionally refuses any strategy without a
*passing* profitability_validations row (see the guard clause there), so a
strategy can never reach LIVE_READY on the strength of paper/shadow/IBKR
paper evidence alone. This step never places or influences real orders.

Steps 7-16 never place real orders and never instantiate IBKRLiveBrokerAdapter —
steps 11-16 place *simulated-fill* orders in the IBKR **paper** account only
(account_id must start "DU"; enforced in IBKRPaperBrokerAdapter, and again,
defensively, in execution/ibkr_paper_pipeline.submit_decision()).
Reaching LIVE_READY means the strategy passed every *automated* readiness stage;
real-money execution still requires manual operator sign-off (see
execution.readiness.LiveReadinessStage.OPERATOR_SIGN_OFF) plus a concrete live
broker implementation — neither of which this task enables.

IBKR paper status mapping (Phase 4.8, same least-invasive approach as LIVE_READY)
───────────────────────────────────────────────────────────────────────────────
No new AutonomousLifecycleManager state was added for IBKR paper trading either
— the lifecycle stays at SHADOW throughout. Instead, strategy_candidates.status
gains 4 new values (strategy_discovery/definitions.py StrategyStatus):
  IB_PAPER_ELIGIBLE  — passed ibkr_paper_eligibility_check
  IB_PAPER_ACTIVE    — passed ibkr_paper_performance_gate (currently placing orders)
  IB_PAPER_DEGRADED  — ibkr paper metrics degraded (not currently used to auto-set;
                       reserved for future finer-grained degradation, see limitation below)
  IB_PAPER_PAUSED    — IBKR_RECONCILIATION_FAILED; also blocks LIVE_READY
IB_PAPER_PAUSED/DEGRADED strategies are blocked from live_readiness_evaluation
by the same lifecycle-state pre-check pattern used for shadow_decay_check.

KNOWN LIMITATION: IBKR positions are account-wide, not tagged per strategy.
This implementation assumes at most one IB_PAPER_ELIGIBLE/ACTIVE strategy
trades a given symbol at a time (enforced in ibkr_paper_pipeline.check_eligibility,
not just assumed) so "this strategy's IBKR position" == "the account's IBKR
position in that symbol". True multi-strategy-same-symbol netting is out of
scope for this PR.

Idempotency notes
──────────────────
- paper_performance_gate / shadow_decay_check / live_readiness_evaluation write
  their PASSED/FAILED/DEGRADED candidate events and recommendations at most
  once per calendar day (see database.event_exists_today /
  recommendation_exists_today), so re-running the pipeline (scheduled or
  manual) the same day never duplicates them.
- candidate_selection additionally guards against a manual same-day rerun
  re-discovering an economically-identical strategy under a new sd_run_id —
  see candidate_signature() below.
- readiness_stages / readiness_reports rows are the one deliberate exception:
  LiveReadinessPipeline.evaluate() always appends a fresh report on every call.
  This is intentional audit-log behaviour (same as autonomous_jobs), not an
  idempotency bug — the *actions* taken on the result (status change, event,
  recommendation) are still deduplicated per day.

Promotion thresholds (all configurable)
────────────────────────────────────────
  min_oos_sharpe            ≥ 0.8
  max_drawdown              ≤ 20 %
  min_profit_factor         ≥ 1.3
  max_profit_factor_cap     ≤ 8.0   (higher → suspicious)
  min_trades                ≥ 25
  max_val_oos_degradation   OOS sharpe ≥ 50 % of validation sharpe
  max_suspicion_score       ≤ 40 / 100
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from typing import Any

import numpy as np

from ..analytics.after_cost_performance import compute_after_cost_performance
from ..core import database
from ..core.timeutils import now_syd, now_syd_iso, today_syd, parse_syd
from ..execution import ibkr_paper_pipeline
from ..execution.adapters import ExecutionService, IBKRPaperBrokerAdapter, ShadowBrokerAdapter
from ..execution.costs import CostConfig, TransactionCostEngine
from ..execution.modes import TradingMode
from ..execution.readiness import LiveReadinessPipeline, LiveReadinessStage
from ..execution.safety import SafetyConfig
from ..governance.lifecycle_manager import AutonomousLifecycleManager, StrategyLifecycleState
from ..paper_trading.session_runner import run_step
from ..portfolio_risk import allocator as portfolio_allocator
from ..portfolio_risk import ledger as portfolio_ledger
from ..portfolio_risk.risk_limits import ExposureTracker, PortfolioRiskLimits, check_portfolio_circuit_breaker
from ..regime.detector import RegimeDetector
from ..shadow.session import ShadowSessionManager
from ..shadow.session_runner import run_shadow_step
from ..strategy_discovery.definitions import (
    FactorType, RiskRules, StrategyDefinition, StrategyRules, UNIVERSES, StrategyStatus,
)
from ..strategy_discovery.pipeline import StrategyDiscoveryPipeline
from ..validation.overfitting import evaluate_overfitting_risk
from ..validation.walk_forward import WalkForwardConfig, WalkForwardResult, run_walk_forward

logger = logging.getLogger(__name__)

PIPELINE_STEPS = [
    "scanner",
    "strategy_discovery",
    "candidate_selection",
    "suspicion_scoring",
    "paper_session_creation",
    "paper_trading_step",
    "paper_performance_gate",
    "shadow_session_creation",
    "shadow_trading_step",
    "shadow_decay_check",
    "ibkr_paper_eligibility_check",
    "portfolio_allocation_and_risk_check",
    "ibkr_paper_order_generation",
    "ibkr_paper_order_submission",
    "ibkr_paper_sync",
    "ibkr_reconciliation",
    "ibkr_paper_performance_gate",
    "profitability_validation",
    "live_readiness_evaluation",
    "lifecycle_transition",
    "decay_check",
    "report_generation",
]

# Module-level lazy singleton — mirrors the pattern already used in
# api/ibkr_router.py. Only ever wraps IBKRPaperBrokerAdapter; the live adapter
# is never imported here.
_ibkr_adapter: "IBKRPaperBrokerAdapter | None" = None
_ibkr_svc: "ExecutionService | None" = None


def _get_ibkr_adapter_and_service() -> tuple["IBKRPaperBrokerAdapter", "ExecutionService"]:
    """
    Lazily create the module-level IBKR paper adapter + service.

    Raises if IBKR is not configured (no secrets / gateway unreachable) —
    every caller in this module catches this and soft-fails the step, the
    same way _step_scanner soft-fails when live_trader isn't installed.
    """
    global _ibkr_adapter, _ibkr_svc
    if _ibkr_adapter is None:
        from ..execution.brokers.ibkr import load_secrets
        secrets = load_secrets()
        secrets.validate()
        _ibkr_adapter = IBKRPaperBrokerAdapter(secrets=secrets)
        _ibkr_svc = ExecutionService(
            _ibkr_adapter,
            safety_config=SafetyConfig(
                enforce_for_modes=[TradingMode.PAPER, TradingMode.SHADOW, TradingMode.LIVE],
            ),
        )
    return _ibkr_adapter, _ibkr_svc

DEFAULT_THRESHOLDS: dict = {
    "min_oos_sharpe":           0.8,
    "max_drawdown":             0.20,
    "min_profit_factor":        1.3,
    "max_profit_factor_cap":    8.0,
    "min_trades":               25,
    "max_val_oos_degradation":  0.50,   # OOS must be ≥ 50 % of val sharpe
    "max_suspicion_score":      40.0,
}

# Paper → shadow promotion gate (step 7)
DEFAULT_PAPER_GATE_THRESHOLDS: dict = {
    "min_paper_days":     30,
    "min_paper_trades":   10,
    "min_paper_sharpe":   0.4,
    "min_paper_return":   0.0,
    "max_paper_drawdown": 0.12,
}

# Shadow decay checkpoint, evaluated before live_readiness_evaluation (step 10)
DEFAULT_SHADOW_DECAY_THRESHOLDS: dict = {
    "min_trades_for_pnl_check": 5,     # need a few fills before net_pnl<0 is meaningful
    "min_shadow_sharpe":        0.3,   # matches ReadinessThresholds.min_shadow_sharpe
    "max_shadow_drawdown":      0.20,  # matches ReadinessThresholds.max_observed_drawdown_pct
    "max_stale_days":           3,     # no new PnL snapshot in N days => stale
    "max_consecutive_errors":   3,     # repeated shadow_trading_step failures
}

# Profitability validation gate (Phase 4.9, step 17) — after-cost + walk-forward
# + overfitting must all clear before a strategy may reach live_readiness_evaluation.
DEFAULT_PROFITABILITY_THRESHOLDS: dict = {
    "min_net_return_after_costs": 0.0,
    "min_edge_after_cost_bps":    0.0,
    "min_after_cost_sharpe":      0.5,
    "max_after_cost_drawdown":    0.20,
    "min_walk_forward_pass_rate": 0.60,
    "min_valid_windows":          4,
    "min_ibkr_fill_rate":         0.90,   # only enforced when source_data_type == IBKR_PAPER
    "max_rejected_order_rate":    0.05,   # only enforced when a rejection rate was observed
}

DEFAULT_N_STRATEGIES = 100   # strategies to generate per run (override lower in tests for speed)


# ── Singleton run-state ───────────────────────────────────────────────────────

_running_job_id: str | None = None


def _now() -> str:
    return now_syd_iso()


# ── Suspicion scoring ─────────────────────────────────────────────────────────

def compute_suspicion_score(candidate: dict) -> tuple[float, list[str]]:
    """
    Deterministic suspicion scorer.  Returns (score 0-100, list[flag]).
    Higher score → more suspicious → less likely to promote.
    """
    score = 0.0
    flags: list[str] = []

    num_trades    = int(candidate.get("num_trades") or 0)
    profit_factor = float(candidate.get("profit_factor") or 0.0)
    max_dd        = abs(float(candidate.get("max_drawdown") or 0.0))
    recent_3m     = float(candidate.get("recent_3m_return") or 0.0)
    n_stocks      = int(candidate.get("n_stocks_tested") or 0)

    train_m = _parse_json(candidate.get("train_metrics"))
    val_m   = _parse_json(candidate.get("val_metrics"))
    oos_m   = _parse_json(candidate.get("oos_metrics"))

    train_sharpe = float((train_m or {}).get("sharpe") or 0.0)
    val_sharpe   = float((val_m   or {}).get("sharpe") or 0.0)
    oos_sharpe   = float((oos_m   or {}).get("sharpe") or 0.0)
    train_trades = int((train_m or {}).get("num_trades") or 0)
    oos_trades   = int((oos_m   or {}).get("num_trades") or 0)

    # 1. Trade count
    if num_trades < 15:
        score += 30
        flags.append(f"critically_few_trades({num_trades})")
    elif num_trades < 30:
        score += 15
        flags.append(f"few_trades({num_trades})")

    # 2. Extremely high profit factor (curve-fitting red flag)
    if profit_factor > 15:
        score += 45  # must exceed the 40-point suspicion gate by itself
        flags.append(f"extreme_profit_factor({profit_factor:.1f})")
    elif profit_factor > 8:
        score += 20
        flags.append(f"very_high_profit_factor({profit_factor:.1f})")
    elif profit_factor > 5:
        score += 10
        flags.append(f"high_profit_factor({profit_factor:.1f})")

    # 3. Train / val / OOS Sharpe instability
    sharpes = [s for s in [train_sharpe, val_sharpe, oos_sharpe] if s != 0.0]
    if len(sharpes) >= 2:
        mean_s = float(np.mean(sharpes))
        if abs(mean_s) > 0.05:
            cv = float(np.std(sharpes)) / abs(mean_s)
            if cv > 1.2:
                score += 20
                flags.append(f"high_period_instability(cv={cv:.2f})")
            elif cv > 0.7:
                score += 10
                flags.append(f"moderate_period_instability(cv={cv:.2f})")

    # 4. OOS underperformance vs train
    if train_sharpe > 0.3 and oos_sharpe < train_sharpe * 0.40:
        score += 15
        flags.append(
            f"oos_collapse(oos={oos_sharpe:.2f}_vs_train={train_sharpe:.2f})"
        )

    # 5. High drawdown
    if max_dd > 0.35:
        score += 15
        flags.append(f"extreme_drawdown({max_dd*100:.1f}%)")
    elif max_dd > 0.25:
        score += 8
        flags.append(f"high_drawdown({max_dd*100:.1f}%)")

    # 6. Recent 3-month negative performance
    if recent_3m < -0.10:
        score += 15
        flags.append(f"bad_recent_3m({recent_3m*100:.1f}%)")
    elif recent_3m < -0.05:
        score += 8
        flags.append(f"negative_recent_3m({recent_3m*100:.1f}%)")

    # 7. Single-symbol concentration (poor generalization signal)
    if n_stocks <= 1:
        score += 12
        flags.append("single_symbol_only")
    elif n_stocks <= 2:
        score += 5
        flags.append(f"narrow_universe({n_stocks}_stocks)")

    # 8. OOS trade count much lower than train (strategy may not fire in recent data)
    if train_trades > 10 and oos_trades < train_trades * 0.25:
        score += 10
        flags.append(
            f"oos_trade_drought(oos={oos_trades}_vs_train={train_trades})"
        )

    return min(score, 100.0), flags


# ── Promotion threshold check ─────────────────────────────────────────────────

def check_promotion_thresholds(
    candidate: dict,
    suspicion_score: float,
    thresholds: dict,
) -> tuple[bool, list[str]]:
    """
    Returns (qualifies, rejection_reasons).
    Qualifies=True only when all thresholds pass.
    """
    reasons: list[str] = []

    oos_m      = _parse_json(candidate.get("oos_metrics")) or {}
    val_m      = _parse_json(candidate.get("val_metrics")) or {}
    oos_sharpe = float(oos_m.get("sharpe") or 0.0)
    val_sharpe = float(val_m.get("sharpe") or 0.0)
    max_dd     = abs(float(candidate.get("max_drawdown") or 0.0))
    pf         = float(candidate.get("profit_factor") or 0.0)
    n_trades   = int(candidate.get("num_trades") or 0)

    if oos_sharpe < thresholds["min_oos_sharpe"]:
        reasons.append(
            f"oos_sharpe {oos_sharpe:.2f} < min {thresholds['min_oos_sharpe']}"
        )
    if max_dd > thresholds["max_drawdown"]:
        reasons.append(
            f"drawdown {max_dd*100:.1f}% > max {thresholds['max_drawdown']*100:.0f}%"
        )
    if pf < thresholds["min_profit_factor"]:
        reasons.append(
            f"profit_factor {pf:.2f} < min {thresholds['min_profit_factor']}"
        )
    if pf > thresholds["max_profit_factor_cap"]:
        reasons.append(
            f"profit_factor {pf:.2f} > cap {thresholds['max_profit_factor_cap']} (suspicious)"
        )
    if n_trades < thresholds["min_trades"]:
        reasons.append(
            f"num_trades {n_trades} < min {thresholds['min_trades']}"
        )
    # Validation-to-OOS degradation gate
    max_deg = thresholds["max_val_oos_degradation"]
    if val_sharpe > 0.1 and oos_sharpe < val_sharpe * (1.0 - max_deg):
        reasons.append(
            f"val→oos degradation "
            f"({(1.0 - oos_sharpe / val_sharpe) * 100:.0f}% > max {max_deg*100:.0f}%)"
        )
    if suspicion_score > thresholds["max_suspicion_score"]:
        reasons.append(
            f"suspicion_score {suspicion_score:.0f} > max "
            f"{thresholds['max_suspicion_score']:.0f}"
        )

    return (len(reasons) == 0), reasons


# ── Structured gate-failure detail (for the Gate Failure Breakdown report) ────
#
# check_promotion_thresholds() / the paper-gate loop below intentionally keep
# emitting plain reason strings (used by candidate_events/recommendations and
# covered by existing tests). These builders recompute the same conditions to
# additionally produce a machine-readable {metric, value, threshold, action}
# record per failed check, so the report can render a table instead of a
# free-text string the user has to parse themselves.

_PROMOTION_CHECK_ACTIONS = {
    "oos_sharpe":          "Improve strategy edge or gather more out-of-sample data before re-testing.",
    "max_drawdown":        "Tighten stop-loss / reduce position sizing to control drawdown.",
    "min_profit_factor":   "Wins don't sufficiently outweigh losses — revisit entry/exit rules.",
    "max_profit_factor":   "Suspiciously high profit factor — likely overfit; re-validate on more data.",
    "num_trades":          "Too few trades for a statistically reliable signal — broaden the universe or loosen entry filters.",
    "val_oos_degradation": "Performance degrades out-of-sample relative to validation — likely overfit to the validation window.",
    "suspicion_score":     "Multiple overfitting red flags detected (see suspicion flags) — manual review recommended.",
}


def build_promotion_failure_checks(
    candidate: dict, suspicion_score: float, thresholds: dict,
) -> list[dict]:
    """Structured (metric/value/threshold/action) detail for each failed check_promotion_thresholds() condition."""
    oos_m      = _parse_json(candidate.get("oos_metrics")) or {}
    val_m      = _parse_json(candidate.get("val_metrics")) or {}
    oos_sharpe = float(oos_m.get("sharpe") or 0.0)
    val_sharpe = float(val_m.get("sharpe") or 0.0)
    max_dd     = abs(float(candidate.get("max_drawdown") or 0.0))
    pf         = float(candidate.get("profit_factor") or 0.0)
    n_trades   = int(candidate.get("num_trades") or 0)

    checks: list[dict] = []
    if oos_sharpe < thresholds["min_oos_sharpe"]:
        checks.append({
            "metric": "oos_sharpe", "label": "OOS Sharpe",
            "value": round(oos_sharpe, 2), "threshold": thresholds["min_oos_sharpe"],
            "comparator": "below minimum",
            "reason": f"OOS Sharpe {oos_sharpe:.2f} < required minimum {thresholds['min_oos_sharpe']}",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["oos_sharpe"],
        })
    if max_dd > thresholds["max_drawdown"]:
        checks.append({
            "metric": "max_drawdown", "label": "Max Drawdown",
            "value": round(max_dd * 100, 1), "threshold": round(thresholds["max_drawdown"] * 100, 0),
            "comparator": "above maximum",
            "reason": f"Max Drawdown {max_dd*100:.1f}% > allowed maximum {thresholds['max_drawdown']*100:.0f}%",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["max_drawdown"],
        })
    if pf < thresholds["min_profit_factor"]:
        checks.append({
            "metric": "min_profit_factor", "label": "Profit Factor (too low)",
            "value": round(pf, 2), "threshold": thresholds["min_profit_factor"],
            "comparator": "below minimum",
            "reason": f"Profit Factor {pf:.2f} < required minimum {thresholds['min_profit_factor']}",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["min_profit_factor"],
        })
    if pf > thresholds["max_profit_factor_cap"]:
        checks.append({
            "metric": "max_profit_factor", "label": "Profit Factor (suspiciously high)",
            "value": round(pf, 2), "threshold": thresholds["max_profit_factor_cap"],
            "comparator": "above cap",
            "reason": f"Profit Factor {pf:.2f} > cap {thresholds['max_profit_factor_cap']} (suspicious)",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["max_profit_factor"],
        })
    if n_trades < thresholds["min_trades"]:
        checks.append({
            "metric": "num_trades", "label": "Trade Count",
            "value": n_trades, "threshold": thresholds["min_trades"],
            "comparator": "below minimum",
            "reason": f"Trade Count {n_trades} < required minimum {thresholds['min_trades']}",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["num_trades"],
        })
    max_deg = thresholds["max_val_oos_degradation"]
    if val_sharpe > 0.1 and oos_sharpe < val_sharpe * (1.0 - max_deg):
        deg_pct = (1.0 - oos_sharpe / val_sharpe) * 100
        checks.append({
            "metric": "val_oos_degradation", "label": "Validation→OOS Degradation",
            "value": round(deg_pct, 0), "threshold": round(max_deg * 100, 0),
            "comparator": "above maximum",
            "reason": f"Validation→OOS Sharpe degradation {deg_pct:.0f}% > max {max_deg*100:.0f}%",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["val_oos_degradation"],
        })
    if suspicion_score > thresholds["max_suspicion_score"]:
        checks.append({
            "metric": "suspicion_score", "label": "Suspicion Score",
            "value": round(suspicion_score, 0), "threshold": thresholds["max_suspicion_score"],
            "comparator": "above maximum",
            "reason": f"Suspicion Score {suspicion_score:.0f} > max {thresholds['max_suspicion_score']:.0f}",
            "suggested_action": _PROMOTION_CHECK_ACTIONS["suspicion_score"],
        })
    return checks


_PAPER_GATE_CHECK_ACTIONS = {
    "paper_days":      "Allow more calendar days in paper trading before re-evaluating for shadow eligibility.",
    "paper_trades":    "Not enough paper trades yet to evaluate — allow more trading days to accumulate fills.",
    "paper_sharpe":    "Live paper performance is weak — keep monitoring or consider retiring the strategy.",
    "paper_return":    "Paper trading is currently unprofitable — keep monitoring before promoting.",
    "paper_drawdown":  "Paper drawdown exceeds tolerance — consider pausing until it recovers.",
    "degradation":     "Session flagged WATCH/DEGRADED by decay checks — investigate before promoting.",
    "last_error":      "Investigate the paper-trading runner error for this strategy's universe/data feed.",
}


def build_paper_gate_failure_checks(session: dict, thresholds: dict, days: int) -> list[dict]:
    """Structured (metric/value/threshold/action) detail for each failed paper-performance-gate condition."""
    t            = thresholds
    trades       = int(session.get("total_trades") or 0)
    sharpe       = float(session.get("sharpe") or 0.0)
    total_return = float(session.get("total_return") or 0.0)
    max_dd       = abs(float(session.get("max_drawdown") or 0.0))
    degradation  = session.get("degradation", "OK")
    last_error   = session.get("last_error") or ""

    checks: list[dict] = []
    if days < t["min_paper_days"]:
        checks.append({
            "metric": "paper_days", "label": "Paper Trading Days",
            "value": days, "threshold": t["min_paper_days"], "comparator": "below minimum",
            "reason": f"Paper Trading Days {days} < required minimum {t['min_paper_days']}",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["paper_days"],
        })
    if trades < t["min_paper_trades"]:
        checks.append({
            "metric": "paper_trades", "label": "Paper Trade Count",
            "value": trades, "threshold": t["min_paper_trades"], "comparator": "below minimum",
            "reason": f"Paper Trade Count {trades} < required minimum {t['min_paper_trades']}",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["paper_trades"],
        })
    if sharpe < t["min_paper_sharpe"]:
        checks.append({
            "metric": "paper_sharpe", "label": "Paper Sharpe",
            "value": round(sharpe, 2), "threshold": t["min_paper_sharpe"], "comparator": "below minimum",
            "reason": f"Paper Sharpe {sharpe:.2f} < required minimum {t['min_paper_sharpe']}",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["paper_sharpe"],
        })
    if total_return < t["min_paper_return"]:
        checks.append({
            "metric": "paper_return", "label": "Paper Return",
            "value": round(total_return, 4), "threshold": t["min_paper_return"], "comparator": "below minimum",
            "reason": f"Paper Return {total_return:.2%} < required minimum {t['min_paper_return']:.2%}",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["paper_return"],
        })
    if max_dd > t["max_paper_drawdown"]:
        checks.append({
            "metric": "paper_drawdown", "label": "Paper Drawdown",
            "value": round(max_dd, 4), "threshold": t["max_paper_drawdown"], "comparator": "above maximum",
            "reason": f"Paper Drawdown {max_dd:.2%} > allowed maximum {t['max_paper_drawdown']:.2%}",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["paper_drawdown"],
        })
    if degradation != "OK":
        checks.append({
            "metric": "degradation", "label": "Session Degradation",
            "value": degradation, "threshold": "OK", "comparator": "not OK",
            "reason": f"Session Degradation is {degradation} (must be OK)",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["degradation"],
        })
    if last_error:
        checks.append({
            "metric": "last_error", "label": "Runner Error",
            "value": last_error, "threshold": "no error", "comparator": "error present",
            "reason": f"Runner error: {last_error!r}",
            "suggested_action": _PAPER_GATE_CHECK_ACTIONS["last_error"],
        })
    return checks


# ── Candidate signature (same-day duplicate detection) ────────────────────────

def candidate_signature(candidate: dict) -> str:
    """
    Stable signature for a strategy candidate based on its economically-meaningful
    fields (universe, template, factors, rules) — NOT its id or ranking score.

    Two candidates generated in separate strategy_discovery runs on the same day
    with an identical signature represent the *same* strategy rediscovered by a
    manual rerun, not a genuinely new idea, and should not be double-processed.

    If none of these fields are populated (e.g. a malformed/partial candidate),
    we fall back to the id so we never falsely collapse distinct records.
    """
    factors  = candidate.get("factors")
    rules    = candidate.get("rules")
    template = candidate.get("template")
    universe = candidate.get("universe")
    if not (factors or rules or template or universe):
        return f"__unsigned__:{candidate.get('id', '')}"

    def _norm(v: Any) -> str:
        parsed = _parse_json(v) if isinstance(v, str) else v
        return json.dumps(parsed, sort_keys=True) if parsed is not None else str(v or "")

    key = "|".join([str(universe or ""), str(template or ""), _norm(factors), _norm(rules)])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ── Paper-session decay check (rule-based) ────────────────────────────────────

def check_session_degradation(session: dict) -> str:
    """Returns 'OK', 'WATCH', or 'DEGRADED'."""
    total_return = float(session.get("total_return") or 0.0)
    max_dd       = abs(float(session.get("max_drawdown") or 0.0))
    sharpe       = float(session.get("sharpe") or 0.0)
    win_rate     = float(session.get("win_rate") or 0.0)
    n_trades     = int(session.get("total_trades") or 0)

    if (
        max_dd > 0.15
        or sharpe < -0.5
        or total_return < -0.15
        or (n_trades >= 10 and win_rate < 0.30)
    ):
        return "DEGRADED"
    if (
        max_dd > 0.08
        or sharpe < 0.0
        or total_return < -0.06
        or (n_trades >= 5 and win_rate < 0.40)
    ):
        return "WATCH"
    return "OK"


# ── Orchestrator ──────────────────────────────────────────────────────────────

class PipelineOrchestrator:
    """
    Step-based, recoverable daily pipeline orchestrator.

    run_once()           — run the full 8-step pipeline once
    resume_failed_job()  — restart a job from its first non-completed step
    get_status()         — return latest job summary
    get_latest_report()  — return latest daily report
    """

    def __init__(
        self,
        thresholds:          dict | None = None,
        n_strategies:        int         = DEFAULT_N_STRATEGIES,
        dry_run:             bool        = False,
        max_runtime_minutes: int         = 120,
        paper_gate_thresholds: dict | None = None,
        shadow_decay_thresholds: dict | None = None,
        profitability_thresholds: dict | None = None,
        walk_forward_config: WalkForwardConfig | dict | None = None,
    ) -> None:
        self.thresholds          = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.n_strategies        = n_strategies
        self.dry_run             = dry_run
        self.max_runtime_minutes = max_runtime_minutes
        self.paper_gate_thresholds = {
            **DEFAULT_PAPER_GATE_THRESHOLDS, **(paper_gate_thresholds or {})
        }
        self.shadow_decay_thresholds = {
            **DEFAULT_SHADOW_DECAY_THRESHOLDS, **(shadow_decay_thresholds or {})
        }
        self.profitability_thresholds = {
            **DEFAULT_PROFITABILITY_THRESHOLDS, **(profitability_thresholds or {})
        }
        if isinstance(walk_forward_config, WalkForwardConfig):
            self.walk_forward_config = walk_forward_config
        else:
            valid = {f for f in WalkForwardConfig.__dataclass_fields__}
            self.walk_forward_config = WalkForwardConfig(
                **{k: v for k, v in (walk_forward_config or {}).items() if k in valid}
            )

    # ── Public API ─────────────────────────────────────────────────────────────

    async def run_once(self, job_id: str | None = None, dry_run: bool | None = None) -> str:
        """
        Execute the full pipeline.  Returns the job_id.
        If job_id is provided (pre-created by the router), it is used directly.
        dry_run overrides self.dry_run if provided.
        """
        global _running_job_id

        effective_dry_run = self.dry_run if dry_run is None else dry_run
        started_at = _now()

        if job_id is None:
            job_id = database.create_autonomous_job(
                config=json.dumps({
                    "thresholds":   self.thresholds,
                    "n_strategies": self.n_strategies,
                    "dry_run":      effective_dry_run,
                })
            )

        _running_job_id = job_id
        database.update_autonomous_job(
            job_id, status="running", dry_run=int(effective_dry_run)
        )

        step_ids: dict[str, str] = {}
        for i, step in enumerate(PIPELINE_STEPS):
            step_ids[step] = database.create_autonomous_job_step(job_id, step, i)

        context: dict[str, Any] = {"__dry_run__": effective_dry_run}
        context["__job_id__"] = job_id
        context["__started_at__"] = started_at
        errors:  list[str]      = []
        completed = 0

        for step in PIPELINE_STEPS:
            # Timeout check
            if self._is_timed_out(started_at):
                database.update_autonomous_job(
                    job_id,
                    status="timeout",
                    completed_at=_now(),
                    current_step=step,
                    error=f"Exceeded max_runtime_minutes={self.max_runtime_minutes}",
                )
                _running_job_id = None
                return job_id

            sid = step_ids[step]
            database.update_autonomous_job(job_id, current_step=step)
            database.update_autonomous_job_step(sid, status="running", started_at=_now())
            database.touch_job_heartbeat(job_id)
            logger.info("[job %s] step=%s starting dry_run=%s", job_id[:8], step, effective_dry_run)

            try:
                result = await self._run_step(step, job_id, context)
                database.update_autonomous_job_step(
                    sid,
                    status="completed",
                    completed_at=_now(),
                    result=json.dumps(result),
                )
                context[step] = result
                completed += 1
                database.update_autonomous_job(job_id, completed_steps=completed)
                logger.info("[job %s] step=%s completed", job_id[:8], step)

            except Exception as exc:
                err_msg = f"{step}: {exc}"
                errors.append(err_msg)
                logger.exception("[job %s] step=%s failed: %s", job_id[:8], step, exc)
                database.update_autonomous_job_step(
                    sid,
                    status="failed",
                    completed_at=_now(),
                    error=str(exc),
                )
                if step in ("scanner", "strategy_discovery"):
                    context[step] = {}
                    continue
                database.update_autonomous_job(
                    job_id,
                    status="failed",
                    completed_at=_now(),
                    current_step=step,
                    error=str(exc),
                )
                _running_job_id = None
                return job_id

        final_status = "completed" if not errors else "partial"
        database.update_autonomous_job(
            job_id,
            status=final_status,
            completed_at=_now(),
            current_step=None,
            completed_steps=completed,
            error="; ".join(errors) if errors else None,
        )
        _running_job_id = None
        logger.info("[job %s] finished status=%s dry_run=%s", job_id[:8], final_status, effective_dry_run)
        return job_id

    def _is_timed_out(self, started_at: str) -> bool:
        if not self.max_runtime_minutes:
            return False
        try:
            start_dt = parse_syd(started_at)
            elapsed = (now_syd() - start_dt).total_seconds() / 60
            return elapsed > self.max_runtime_minutes
        except Exception:
            return False

    async def resume_failed_job(self, job_id: str) -> str:
        """Resume a failed/partial job from its first non-completed step."""
        global _running_job_id

        job = database.get_autonomous_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        if job["status"] == "running":
            raise ValueError("Job is already running")
        if job["status"] == "completed":
            raise ValueError("Job already completed successfully")

        steps = {s["step_name"]: s for s in database.get_autonomous_job_steps(job_id)}
        config = _parse_json(job.get("config")) or {}
        thresholds   = config.get("thresholds", self.thresholds)
        n_strategies = config.get("n_strategies", self.n_strategies)

        # Restore thresholds from job config
        self.thresholds   = thresholds
        self.n_strategies = n_strategies

        _running_job_id = job_id
        database.update_autonomous_job(job_id, status="running", error=None)

        # Restore dry_run flag from original job config
        dry_run_flag = bool(config.get("dry_run", False)) or bool(int(job.get("dry_run") or 0))
        context: dict[str, Any] = {
            "__dry_run__": dry_run_flag,
            "__job_id__":  job_id,
            "__started_at__": job.get("started_at") or _now(),
        }
        errors:  list[str]      = []
        completed = int(job.get("completed_steps") or 0)

        for step in PIPELINE_STEPS:
            step_rec = steps.get(step)
            if step_rec and step_rec["status"] == "completed":
                context[step] = _parse_json(step_rec.get("result")) or {}
                continue

            sid = step_rec["id"] if step_rec else database.create_autonomous_job_step(
                job_id, step, PIPELINE_STEPS.index(step)
            )
            database.update_autonomous_job(job_id, current_step=step)
            database.update_autonomous_job_step(
                sid, status="running", started_at=_now(), error=None
            )
            database.touch_job_heartbeat(job_id)
            logger.info("[resume %s] step=%s starting", job_id[:8], step)

            try:
                result = await self._run_step(step, job_id, context)
                database.update_autonomous_job_step(
                    sid,
                    status="completed",
                    completed_at=_now(),
                    result=json.dumps(result),
                )
                context[step] = result
                completed += 1
                database.update_autonomous_job(job_id, completed_steps=completed)

            except Exception as exc:
                err_msg = f"{step}: {exc}"
                errors.append(err_msg)
                logger.exception("[resume %s] step=%s failed: %s", job_id[:8], step, exc)
                database.update_autonomous_job_step(
                    sid, status="failed", completed_at=_now(), error=str(exc)
                )
                context[step] = {}
                if step not in ("scanner", "strategy_discovery"):
                    database.update_autonomous_job(
                        job_id,
                        status="failed",
                        completed_at=_now(),
                        current_step=step,
                        error=str(exc),
                    )
                    _running_job_id = None
                    return job_id

        final_status = "completed" if not errors else "partial"
        database.update_autonomous_job(
            job_id,
            status=final_status,
            completed_at=_now(),
            current_step=None,
            completed_steps=completed,
            error="; ".join(errors) if errors else None,
        )
        _running_job_id = None
        return job_id

    def get_status(self) -> dict:
        jobs = database.get_autonomous_jobs(limit=1)
        latest = jobs[0] if jobs else None
        ibkr_health = database.get_recent_ibkr_gateway_health_snapshots(limit=1)
        ibkr_health = ibkr_health[0] if ibkr_health else None
        pending_recs = database.get_autonomous_recommendations(status="pending", limit=200)
        return {
            "is_running":       _running_job_id is not None,
            "running_job_id":   _running_job_id,
            "latest_job":       latest,
            "latest_report":    database.get_latest_autonomous_report(),
            "ibkr_gateway":     ibkr_health,
            "pending_recommendations_count": len(pending_recs),
            "cycle_status_summary": _synthesize_cycle_status(latest, ibkr_health, pending_recs),
        }

    def get_latest_report(self) -> dict | None:
        return database.get_latest_autonomous_report()

    # ── Step dispatch ──────────────────────────────────────────────────────────

    async def _run_step(
        self,
        step:    str,
        job_id:  str,
        context: dict,
    ) -> dict:
        if step == "scanner":
            return await asyncio.to_thread(self._step_scanner)
        if step == "strategy_discovery":
            return await self._step_strategy_discovery(job_id, context)
        if step == "candidate_selection":
            return await asyncio.to_thread(self._step_candidate_selection, context)
        if step == "suspicion_scoring":
            return await asyncio.to_thread(self._step_suspicion_scoring, context)
        if step == "paper_session_creation":
            return await asyncio.to_thread(
                self._step_paper_session_creation, job_id, context
            )
        if step == "paper_trading_step":
            return await self._step_paper_trading(job_id, context)
        if step == "paper_performance_gate":
            return await asyncio.to_thread(
                self._step_paper_performance_gate, job_id, context
            )
        if step == "shadow_session_creation":
            return await asyncio.to_thread(
                self._step_shadow_session_creation, job_id, context
            )
        if step == "shadow_trading_step":
            return await self._step_shadow_trading(job_id, context)
        if step == "shadow_decay_check":
            return await asyncio.to_thread(
                self._step_shadow_decay_check, job_id, context
            )
        if step == "ibkr_paper_eligibility_check":
            return await asyncio.to_thread(
                self._step_ibkr_paper_eligibility_check, job_id, context
            )
        if step == "portfolio_allocation_and_risk_check":
            return await asyncio.to_thread(
                self._step_portfolio_allocation_and_risk_check, job_id, context
            )
        if step == "ibkr_paper_order_generation":
            return await asyncio.to_thread(
                self._step_ibkr_paper_order_generation, job_id, context
            )
        if step == "ibkr_paper_order_submission":
            return await asyncio.to_thread(
                self._step_ibkr_paper_order_submission, job_id, context
            )
        if step == "ibkr_paper_sync":
            return await asyncio.to_thread(self._step_ibkr_paper_sync, job_id, context)
        if step == "ibkr_reconciliation":
            return await asyncio.to_thread(self._step_ibkr_reconciliation, job_id, context)
        if step == "ibkr_paper_performance_gate":
            return await asyncio.to_thread(
                self._step_ibkr_paper_performance_gate, job_id, context
            )
        if step == "profitability_validation":
            return await asyncio.to_thread(
                self._step_profitability_validation, job_id, context
            )
        if step == "live_readiness_evaluation":
            return await asyncio.to_thread(
                self._step_live_readiness_evaluation, job_id, context
            )
        if step == "lifecycle_transition":
            return await asyncio.to_thread(
                self._step_lifecycle_transition, job_id, context
            )
        if step == "decay_check":
            return await asyncio.to_thread(self._step_decay_check, job_id, context)
        if step == "report_generation":
            return await asyncio.to_thread(
                self._step_report_generation, job_id, context
            )
        raise ValueError(f"Unknown step: {step}")

    # ── Step 1: Scanner ───────────────────────────────────────────────────────

    def _step_scanner(self) -> dict:
        try:
            from ..scanner.daily_scanner import DailyScanner
            scanner   = DailyScanner(persist=True)
            results   = scanner.scan(universe_name="nasdaq100", top_n=20)
            symbols   = [r.symbol for r in results]
            top_scores = [{"symbol": r.symbol, "score": r.score} for r in results[:10]]
            logger.info("Scanner: %d symbols ranked, top=%s", len(results), symbols[:5])
            return {"symbols_found": len(results), "symbols": symbols, "top_symbols": top_scores}
        except ImportError:
            logger.warning("Scanner skipped: live_trader module not available")
            return {"symbols_found": 0, "symbols": [], "top_symbols": [], "skipped": True}

    # ── Step 2: Strategy Discovery ────────────────────────────────────────────

    async def _step_strategy_discovery(self, job_id: str, context: dict | None = None) -> dict:
        run_id   = str(uuid.uuid4())
        context  = context or {}
        dry_run  = context.get("__dry_run__", False)
        pipeline = StrategyDiscoveryPipeline(
            filter_config=None,
            ranking_weights=None,
        )

        # Wire the daily scanner's ranked symbols into discovery as dynamic
        # "SCANNER_TOP_N" universes, so this step actually evaluates what the
        # scanner surfaced instead of only the static hardcoded UNIVERSES.
        # generate_candidates() expands template x params x universes, so a
        # single universe caps total unique combos well below n_strategies
        # (e.g. ~86 for the current template set); sharding the scanner's
        # symbols across a handful of universes lets every template run
        # against multiple scanner-sourced symbol subsets, so discovery can
        # actually reach the requested scale instead of being silently capped.
        # Falls back to the default universes when the scanner found nothing
        # (e.g. skipped due to a missing dependency) so discovery still runs.
        scanner_ctx     = context.get("scanner", {})
        scanner_symbols = [s for s in (scanner_ctx.get("symbols") or []) if s]
        universes:        list[str] | None = None
        universe_symbols: dict[str, list[str]] | None = None
        if scanner_symbols:
            shard_size = 5
            shards = [
                scanner_symbols[i:i + shard_size]
                for i in range(0, len(scanner_symbols), shard_size)
            ]
            universe_symbols = {
                f"SCANNER_TOP_{i + 1}": shard for i, shard in enumerate(shards)
            }
            universes = list(universe_symbols.keys())
            logger.info(
                "[job %s] Strategy discovery using %d scanner-ranked symbols "
                "split into %d universes: %s",
                job_id[:8], len(scanner_symbols), len(universes), scanner_symbols[:10],
            )
        else:
            logger.info(
                "[job %s] Strategy discovery: no scanner symbols available, "
                "falling back to default universes",
                job_id[:8],
            )

        database.create_sd_run(run_id=run_id, config=json.dumps({
            "source": "autonomous_os",
            "job_id": job_id,
            "dry_run": dry_run,
            "universes": universes,
        }))
        await pipeline.run(
            run_id=run_id,
            n_strategies=self.n_strategies,
            universes=universes,
            templates=None,
            universe_symbols=universe_symbols,
        )
        # Mark candidates as dry_run=1 so they are excluded from production flows
        marked = 0
        if dry_run:
            marked = database.mark_sd_run_candidates_dry_run(run_id, job_id)
            logger.info(
                "[job %s] dry_run: marked %d candidates as dry_run=1 (run=%s)",
                job_id[:8], marked, run_id[:8],
            )
        run_info = database.get_sd_runs(limit=100)
        this_run = next((r for r in run_info if r["id"] == run_id), {})
        return {
            "sd_run_id":   run_id,
            "n_generated": this_run.get("n_generated", 0),
            "n_passed":    this_run.get("n_passed", 0),
            "dry_run":     dry_run,
            "dry_run_candidates_marked": marked if dry_run else 0,
        }

    # ── Step 3: Candidate Selection ───────────────────────────────────────────

    def _step_candidate_selection(self, context: dict) -> dict:
        sd_ctx    = context.get("strategy_discovery", {})
        sd_run_id = sd_ctx.get("sd_run_id")
        dry_run   = context.get("__dry_run__", False)
        job_id    = context.get("__job_id__", "")
        # In dry_run mode: include this run's dry_run=1 candidates so we can
        # simulate what would be scored/promoted (no actual promotion happens).
        # In live mode: exclude all dry_run=1 candidates (default behaviour).
        candidates = database.get_strategy_candidates(
            run_id=sd_run_id,
            passed_only=True,
            limit=50,
            exclude_dry_run=not dry_run,
        )
        # Sort by ranking_score descending
        candidates.sort(key=lambda c: float(c.get("ranking_score") or 0.0), reverse=True)

        # Same-day duplicate-signature guard: a manual rerun of the pipeline
        # re-triggers strategy_discovery, which generates a *new* sd_run_id with
        # its own fresh candidate rows. Without this check those rows would be
        # scored/promoted a second time even though they represent the same
        # underlying strategy already processed earlier today. This never
        # deletes rows or events — duplicates are simply excluded from
        # `candidate_ids` and recorded via a DUPLICATE_SKIPPED event.
        skipped_duplicate = 0
        duplicate_details: list[dict] = []
        if not dry_run and candidates:
            seen_today = {
                candidate_signature(c)
                for c in database.get_strategy_candidates_created_today(
                    exclude_run_id=sd_run_id, exclude_dry_run=True
                )
            }
            seen_this_batch: set[str] = set()
            deduped: list[dict] = []
            for c in candidates:
                sig = candidate_signature(c)
                if sig in seen_today or sig in seen_this_batch:
                    skipped_duplicate += 1
                    duplicate_details.append({
                        "id":     c["id"],
                        "name":   c.get("name", c["id"][:8]),
                        "reason": "Equivalent strategy already generated earlier today",
                    })
                    database.save_candidate_event({
                        "candidate_id": c["id"],
                        "event_type":   "DUPLICATE_SKIPPED",
                        "reason":       "Equivalent strategy already generated earlier today",
                        "metadata":     {"signature": sig},
                        "job_id":       job_id,
                        "dry_run":      False,
                    })
                    continue
                seen_this_batch.add(sig)
                deduped.append(c)
            candidates = deduped

        top = candidates[:20]
        logger.info(
            "Candidate selection: %d passed, selected top %d, skipped_duplicate=%d",
            len(candidates), len(top), skipped_duplicate,
        )
        return {
            "total_passed":      len(candidates),
            "selected_count":    len(top),
            "candidate_ids":     [c["id"] for c in top],
            "skipped_duplicate": skipped_duplicate,
            "duplicate_details": duplicate_details,
        }

    # ── Step 4: Suspicion Scoring ─────────────────────────────────────────────

    def _step_suspicion_scoring(self, context: dict) -> dict:
        ids       = context.get("candidate_selection", {}).get("candidate_ids", [])
        scored:   list[dict] = []
        for cid in ids:
            candidate = database.get_strategy_candidate(cid)
            if not candidate:
                continue
            score, flags = compute_suspicion_score(candidate)
            scored.append({
                "id":    cid,
                "name":  candidate.get("name", ""),
                "score": score,
                "flags": flags,
            })
            logger.debug(
                "Suspicion score for %s (%s): %.0f flags=%s",
                candidate.get("name", ""), cid[:8], score, flags
            )
        scored.sort(key=lambda s: s["score"])
        logger.info("Suspicion scoring: %d candidates scored", len(scored))

        dry_run = context.get("__dry_run__", False)
        job_id_ctx = context.get("__job_id__", "")
        for scored_item in scored:
            # Day-scoped idempotency: a manual same-day rerun re-scores the same
            # candidate (score is a pure function of its metrics) but must not
            # write a second SCORED audit event for it.
            if database.event_exists_today(scored_item["id"], "SCORED"):
                continue
            database.save_candidate_event({
                "candidate_id": scored_item["id"],
                "event_type":   "SCORED",
                "reason":       f"suspicion_score={scored_item['score']:.0f} flags={scored_item['flags']}",
                "metadata":     {"score": scored_item["score"], "flags": scored_item["flags"]},
                "job_id":       job_id_ctx,
                "dry_run":      dry_run,
            })

        return {"scores": scored}

    # ── Step 5: Paper Session Creation ────────────────────────────────────────

    def _step_paper_session_creation(self, job_id: str, context: dict) -> dict:
        dry_run    = context.get("__dry_run__", False)
        scores     = context.get("suspicion_scoring", {}).get("scores", [])
        scores_map = {s["id"]: s for s in scores}
        promoted     = 0
        flagged      = 0  # promoted with warnings — subset of promoted, not blocked
        skipped      = 0
        promoted_ids:  list[str]  = []
        would_promote: list[dict] = []
        would_reject:  list[dict] = []

        for cid, score_info in scores_map.items():
            candidate = database.get_strategy_candidate(cid)
            if not candidate:
                continue

            # Hard guard: never promote a dry_run candidate into production
            if candidate.get("dry_run") and not dry_run:
                skipped += 1
                continue

            # Idempotency: check ALL sessions (any status), not just ACTIVE
            existing_sessions = database.get_paper_sessions_for_candidate(cid)
            if existing_sessions:
                skipped += 1
                continue

            # Idempotency: skip if already in paper/live status
            status = candidate.get("status", "")
            if status in (
                StrategyStatus.PAPER_TRADING.value,
                StrategyStatus.LIVE_READY.value,
            ):
                skipped += 1
                continue

            # PASSED_WITH_WARNINGS candidates auto-promote to paper trading like any
            # other candidate — paper trading is the risk-free validation stage, so
            # a warning shouldn't block entry into it. The warning is preserved and
            # flagged on the session (see below) rather than gating promotion; human
            # attention is reserved for true policy exceptions (live deployment,
            # threshold/policy changes, emergency overrides).
            has_warnings = candidate.get("candidate_classification") == "PASSED_WITH_WARNINGS"
            warning_reasons: list = candidate.get("filter_warnings") or []
            if isinstance(warning_reasons, str):
                import json as _json
                try:
                    warning_reasons = _json.loads(warning_reasons)
                except Exception:
                    warning_reasons = []

            suspicion = score_info["score"]
            qualifies, rejection_reasons = check_promotion_thresholds(
                candidate, suspicion, self.thresholds
            )

            oos_sharpe = float(
                (_parse_json(candidate.get("oos_metrics")) or {}).get("sharpe") or 0.0
            )
            candidate_name = candidate.get("name", cid[:8])

            if qualifies:
                would_promote.append({"id": cid, "name": candidate_name, "suspicion": suspicion})
                if not dry_run:
                    try:
                        # Idempotency: check recommendation before creating
                        if not database.recommendation_exists(job_id, cid, "promote_to_paper"):
                            database.set_strategy_candidate_status(
                                cid, StrategyStatus.PAPER_TRADING_CANDIDATE.value
                            )
                            # Flagged (warning) candidates get reduced position sizing
                            # rather than blocked entry — smaller initial priority,
                            # not a human approval gate.
                            max_position_pct = 0.05 if has_warnings else 0.10
                            session = database.create_paper_session(
                                strategy_candidate_id=cid,
                                initial_cash=100_000.0,
                                notes=(
                                    f"Auto-promoted by autonomous pipeline (job {job_id[:8]})"
                                    + (" — flagged: " + "; ".join(warning_reasons) if has_warnings else "")
                                ),
                                config=json.dumps({
                                    "fee_rate":             0.0005,
                                    "slippage_rate":        0.001,
                                    "max_open_positions":   10,
                                    "max_position_pct":     max_position_pct,
                                    "min_cash_buffer_pct":  0.05,
                                    "allow_fractional_shares": True,
                                }),
                                origin_classification=candidate.get("candidate_classification"),
                                warning_reasons=warning_reasons if has_warnings else None,
                            )
                            database.update_paper_session(session["id"], {"status": "ACTIVE"})
                            database.set_strategy_candidate_status(
                                cid, StrategyStatus.PAPER_TRADING.value
                            )
                            database.save_autonomous_recommendation({
                                "job_id":              job_id,
                                "recommendation_type": "promote_to_paper_with_warnings" if has_warnings else "promote_to_paper",
                                "candidate_id":        cid,
                                "session_id":          session["id"],
                                "title":               (
                                    f"⚠ Auto-promoted (flagged): {candidate_name}" if has_warnings
                                    else f"Auto-promoted: {candidate_name}"
                                ),
                                "reason":              (
                                    f"OOS sharpe={oos_sharpe:.2f}, "
                                    f"suspicion_score={suspicion:.0f}/100"
                                    + (f" — warnings: {'; '.join(warning_reasons)}" if has_warnings else "")
                                ),
                                "data": {
                                    "session_id":      session["id"],
                                    "suspicion_score": suspicion,
                                    "suspicion_flags": score_info["flags"],
                                    "has_warnings":    has_warnings,
                                    "warning_reasons": warning_reasons,
                                },
                                "status":          "auto_executed",
                                "suspicion_score": suspicion,
                                "auto_executed":   True,
                                "dry_run":         False,
                            })
                            database.save_candidate_event({
                                "candidate_id": cid,
                                "event_type":   "PROMOTED_TO_PAPER",
                                "from_status":  StrategyStatus.PAPER_TRADING_CANDIDATE.value,
                                "to_status":    StrategyStatus.PAPER_TRADING.value,
                                "reason":       f"Auto-promoted: suspicion={suspicion:.0f}/100",
                                "metadata": {
                                    "session_id":        session["id"],
                                    "oos_sharpe":        oos_sharpe,
                                    "suspicion_score":   suspicion,
                                    "suspicion_flags":   score_info["flags"],
                                    "has_warnings":      has_warnings,
                                    "warning_reasons":   warning_reasons,
                                },
                                "job_id":  job_id,
                                "dry_run": False,
                            })
                            promoted += 1
                            promoted_ids.append(cid)
                            if has_warnings:
                                flagged += 1
                            logger.info(
                                "Auto-promoted %s → session %s (suspicion=%.0f%s)",
                                candidate_name, session["id"][:8], suspicion,
                                ", flagged" if has_warnings else "",
                            )
                    except Exception as exc:
                        logger.warning("Failed to promote %s: %s", cid[:8], exc)
                else:
                    # Dry run — record what WOULD happen
                    if not database.recommendation_exists(job_id, cid, "promote_to_paper"):
                        database.save_autonomous_recommendation({
                            "job_id":              job_id,
                            "recommendation_type": "promote_to_paper_with_warnings" if has_warnings else "promote_to_paper",
                            "candidate_id":        cid,
                            "title":               (
                                f"[DRY RUN] Would promote (flagged): {candidate_name}" if has_warnings
                                else f"[DRY RUN] Would promote: {candidate_name}"
                            ),
                            "reason":              (
                                f"OOS sharpe={oos_sharpe:.2f}, "
                                f"suspicion_score={suspicion:.0f}/100"
                                + (f" — warnings: {'; '.join(warning_reasons)}" if has_warnings else "")
                            ),
                            "data": {
                                "suspicion_score": suspicion,
                                "suspicion_flags": score_info["flags"],
                                "has_warnings":    has_warnings,
                                "warning_reasons": warning_reasons,
                                "dry_run":         True,
                            },
                            "status":          "dry_run_pending",
                            "suspicion_score": suspicion,
                            "dry_run":         True,
                        })
                        database.save_candidate_event({
                            "candidate_id": cid,
                            "event_type":   "DRY_RUN_WOULD_PROMOTE",
                            "reason":       f"Dry run: would promote with suspicion={suspicion:.0f}/100",
                            "metadata":     {
                                "suspicion_score": suspicion, "oos_sharpe": oos_sharpe,
                                "has_warnings": has_warnings, "warning_reasons": warning_reasons,
                            },
                            "job_id":       job_id,
                            "dry_run":      True,
                        })
                    promoted += 1
                    if has_warnings:
                        flagged += 1
            else:
                would_reject.append({
                    "id": cid, "name": candidate_name,
                    "reasons": rejection_reasons, "suspicion": suspicion,
                    "checks": build_promotion_failure_checks(candidate, suspicion, self.thresholds),
                })
                if not database.recommendation_exists(job_id, cid, "review_candidate"):
                    database.save_autonomous_recommendation({
                        "job_id":              job_id,
                        "recommendation_type": "review_candidate",
                        "candidate_id":        cid,
                        "title":               f"Review rejected: {candidate_name}",
                        "reason":              "; ".join(rejection_reasons),
                        "data": {
                            "rejection_reasons": rejection_reasons,
                            "suspicion_score":   suspicion,
                            "suspicion_flags":   score_info["flags"],
                            "dry_run":           dry_run,
                        },
                        "status":          "pending",
                        "suspicion_score": suspicion,
                        "dry_run":         dry_run,
                    })
                # Day-scoped idempotency: a manual same-day rerun must not write a
                # second REJECTED_BY_RULES audit event for the same candidate,
                # independent of the (job-scoped) recommendation check above.
                if not database.event_exists_today(cid, "REJECTED_BY_RULES"):
                    database.save_candidate_event({
                        "candidate_id": cid,
                        "event_type":   "REJECTED_BY_RULES",
                        "reason":       "; ".join(rejection_reasons[:3]),
                        "metadata":     {
                            "rejection_reasons": rejection_reasons,
                            "suspicion_score":   suspicion,
                        },
                        "job_id":  job_id,
                        "dry_run": dry_run,
                    })
                skipped += 1

        logger.info(
            "Paper session creation: promoted=%d (flagged=%d) skipped=%d dry_run=%s",
            promoted, flagged, skipped, dry_run
        )
        return {
            "promoted":      promoted,
            "flagged":       flagged,
            "skipped":       skipped,
            "promoted_ids":  promoted_ids,
            "would_promote": would_promote,
            "would_reject":  would_reject,
            "dry_run":       dry_run,
        }

    # ── Step 6: Paper Trading Step ────────────────────────────────────────────

    async def _step_paper_trading(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        active_sessions = database.get_paper_sessions(status="ACTIVE")

        if dry_run:
            return {
                "sessions_found":   len(active_sessions),
                "sessions_updated": 0,
                "errors":           [],
                "dry_run":          True,
                "skipped_reason":   "dry_run mode — no paper trading steps executed",
            }

        updated = 0
        errors: list[str] = []
        for sess in active_sessions:
            try:
                await asyncio.to_thread(run_step, sess["id"])
                updated += 1
            except Exception as exc:
                err = f"session {sess['id'][:8]}: {exc}"
                errors.append(err)
                logger.warning("[paper_trading_step] %s", err)

        logger.info(
            "Paper trading step: %d/%d sessions updated, %d errors",
            updated, len(active_sessions), len(errors)
        )
        return {
            "sessions_found":   len(active_sessions),
            "sessions_updated": updated,
            "errors":           errors,
        }

    # ── Step 7: Paper Performance Gate ────────────────────────────────────────

    def _step_paper_performance_gate(self, job_id: str, context: dict) -> dict:
        """
        Evaluate every ACTIVE paper session against DEFAULT_PAPER_GATE_THRESHOLDS.
        Passing sessions are recommended for promotion to shadow mode (handled by
        the next step). Idempotent: a candidate is evaluated at most once per
        calendar day, regardless of how many times the pipeline runs today.
        """
        dry_run = context.get("__dry_run__", False)
        t = self.paper_gate_thresholds
        active_sessions = database.get_paper_sessions(status="ACTIVE")

        evaluated = 0
        passed_ids:  list[str] = []
        failed_ids:  list[str] = []
        would_pass:  list[dict] = []
        would_fail:  list[dict] = []

        for sess in active_sessions:
            candidate_id = sess.get("strategy_candidate_id")
            if not candidate_id:
                continue

            # Idempotency: skip candidates already gated today
            if (
                database.event_exists_today(candidate_id, "PAPER_GATE_PASSED")
                or database.event_exists_today(candidate_id, "PAPER_GATE_FAILED")
            ):
                continue

            started_at = sess.get("started_at") or _now()
            try:
                days = (now_syd() - parse_syd(started_at)).days
            except Exception:
                days = 0

            trades      = int(sess.get("total_trades") or 0)
            sharpe      = float(sess.get("sharpe") or 0.0)
            total_return = float(sess.get("total_return") or 0.0)
            max_dd      = abs(float(sess.get("max_drawdown") or 0.0))
            degradation = sess.get("degradation", "OK")
            last_error  = sess.get("last_error") or ""

            reasons: list[str] = []
            if days < t["min_paper_days"]:
                reasons.append(f"paper_days {days} < min {t['min_paper_days']}")
            if trades < t["min_paper_trades"]:
                reasons.append(f"paper_trades {trades} < min {t['min_paper_trades']}")
            if sharpe < t["min_paper_sharpe"]:
                reasons.append(f"paper_sharpe {sharpe:.2f} < min {t['min_paper_sharpe']}")
            if total_return < t["min_paper_return"]:
                reasons.append(f"paper_return {total_return:.4f} < min {t['min_paper_return']}")
            if max_dd > t["max_paper_drawdown"]:
                reasons.append(f"paper_drawdown {max_dd:.2%} > max {t['max_paper_drawdown']:.2%}")
            if degradation != "OK":
                reasons.append(f"degradation={degradation} (must be OK)")
            if last_error:
                reasons.append(f"last_error={last_error!r}")

            evaluated += 1
            qualifies = len(reasons) == 0
            candidate = database.get_strategy_candidate(candidate_id)
            candidate_name = (candidate or {}).get("name", candidate_id[:8])
            metrics = {
                "paper_days": days, "paper_trades": trades, "paper_sharpe": sharpe,
                "paper_return": total_return, "paper_drawdown": max_dd,
                "degradation": degradation,
            }

            if qualifies:
                passed_ids.append(candidate_id)
                would_pass.append({"id": candidate_id, "name": candidate_name, "reasons": reasons, **metrics})
            else:
                failed_ids.append(candidate_id)
                would_fail.append({
                    "id": candidate_id, "name": candidate_name, "reasons": reasons, **metrics,
                    "checks": build_paper_gate_failure_checks(sess, t, days),
                })

            if dry_run:
                continue

            if qualifies:
                database.save_candidate_event({
                    "candidate_id": candidate_id,
                    "event_type":   "PAPER_GATE_PASSED",
                    "reason":       "Paper performance gate passed — eligible for shadow mode",
                    "metadata":     metrics,
                    "job_id":       job_id,
                    "dry_run":      False,
                })
                if not database.recommendation_exists_today(candidate_id, "promote_to_shadow"):
                    database.save_autonomous_recommendation({
                        "job_id":              job_id,
                        "recommendation_type": "promote_to_shadow",
                        "candidate_id":        candidate_id,
                        "session_id":          sess["id"],
                        "title":               f"Paper gate passed: {candidate_name}",
                        "reason":              f"sharpe={sharpe:.2f}, days={days}, trades={trades}",
                        "data":                metrics,
                        "status":              "auto_executed",
                        "auto_executed":       True,
                        "dry_run":             False,
                    })
            else:
                database.save_candidate_event({
                    "candidate_id": candidate_id,
                    "event_type":   "PAPER_GATE_FAILED",
                    "reason":       "; ".join(reasons),
                    "metadata":     {**metrics, "reasons": reasons},
                    "job_id":       job_id,
                    "dry_run":      False,
                })

        logger.info(
            "Paper performance gate: evaluated=%d passed=%d failed=%d dry_run=%s",
            evaluated, len(passed_ids), len(failed_ids), dry_run,
        )
        return {
            "evaluated":  evaluated,
            "passed":     len(passed_ids),
            "failed":     len(failed_ids),
            "passed_ids": passed_ids,
            "failed_ids": failed_ids,
            "would_pass": would_pass,
            "would_fail": would_fail,
            "dry_run":    dry_run,
        }

    # ── Step 8: Shadow Session Creation ───────────────────────────────────────

    def _step_shadow_session_creation(self, job_id: str, context: dict) -> dict:
        """
        Create a shadow session for every candidate that passed the paper gate
        this run. Duplicate-protected: skips candidates that already have an
        active shadow session. Never calls IBKR paper/live order APIs — shadow
        fills are fully simulated via ShadowBroker.
        """
        dry_run = context.get("__dry_run__", False)
        passed_ids = context.get("paper_performance_gate", {}).get("passed_ids", [])

        created = 0
        skipped = 0
        would_create: list[dict] = []
        manager = ShadowSessionManager()
        lifecycle = AutonomousLifecycleManager()

        for cid in passed_ids:
            candidate = database.get_strategy_candidate(cid)
            if not candidate:
                skipped += 1
                continue

            # Hard guard: never promote a dry_run candidate into production
            if candidate.get("dry_run") and not dry_run:
                skipped += 1
                continue

            # Duplicate protection: skip if an active shadow session already exists
            if database.get_shadow_sessions_for_strategy(cid, status="active"):
                skipped += 1
                continue

            candidate_name = candidate.get("name", cid[:8])
            universe = UNIVERSES.get(candidate.get("universe", ""), [])

            if dry_run:
                would_create.append({"id": cid, "name": candidate_name})
                continue

            session = manager.create_session(
                strategy_id=cid,
                strategy_name=candidate_name,
                universe=universe,
                starting_capital=100_000.0,
            )
            database.save_candidate_event({
                "candidate_id": cid,
                "event_type":   "PROMOTED_TO_SHADOW",
                "reason":       "Auto-promoted to shadow mode after paper gate pass",
                "metadata":     {"shadow_session_id": session.session_id},
                "job_id":       job_id,
                "dry_run":      False,
            })

            current = database.get_lifecycle(cid)
            current_state = (current or {}).get("status", StrategyLifecycleState.PAPER.value)
            if current_state != StrategyLifecycleState.SHADOW.value:
                lifecycle.transition(
                    cid, StrategyLifecycleState.SHADOW,
                    reason="Promoted to shadow after paper gate pass",
                    triggered_by="autonomous_pipeline",
                    current_state=current_state,
                )
            created += 1

        logger.info(
            "Shadow session creation: created=%d skipped=%d dry_run=%s",
            created, skipped, dry_run,
        )
        return {
            "candidates_evaluated": len(passed_ids),
            "sessions_created":     created,
            "skipped":              skipped,
            "would_create":         would_create if dry_run else [],
            "dry_run":              dry_run,
        }

    # ── Step 9: Shadow Trading Step ───────────────────────────────────────────

    async def _step_shadow_trading(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        active_sessions = database.list_shadow_sessions(status="active")

        if dry_run:
            return {
                "sessions_found":   len(active_sessions),
                "sessions_updated": 0,
                "errors":           [],
                "dry_run":          True,
                "skipped_reason":   "dry_run mode — no shadow trading steps executed",
            }

        updated = 0
        errors: list[str] = []
        for sess in active_sessions:
            try:
                await asyncio.to_thread(run_shadow_step, sess["session_id"])
                updated += 1
            except Exception as exc:
                err = f"session {sess['session_id'][:8]}: {exc}"
                errors.append(err)
                logger.warning("[shadow_trading_step] %s", err)
                # Logged (not day-scoped) so shadow_decay_check can detect
                # *repeated* runner failures via count_candidate_events().
                strategy_id = sess.get("strategy_id")
                if strategy_id:
                    database.save_candidate_event({
                        "candidate_id": strategy_id,
                        "event_type":   "SHADOW_RUNNER_ERROR",
                        "reason":       str(exc),
                        "metadata":     {"session_id": sess["session_id"]},
                        "job_id":       job_id,
                        "dry_run":      False,
                    })

        logger.info(
            "Shadow trading step: %d/%d sessions updated, %d errors",
            updated, len(active_sessions), len(errors),
        )
        return {
            "sessions_found":   len(active_sessions),
            "sessions_updated": updated,
            "errors":           errors,
        }

    # ── Step 10: Shadow Decay Check ───────────────────────────────────────────

    def _step_shadow_decay_check(self, job_id: str, context: dict) -> dict:
        """
        Evaluate every active shadow session for material degradation *before*
        live_readiness_evaluation runs, mirroring the paper-session decay_check.

        A session is flagged degraded when it shows one of:
          - net PnL < 0 after min_trades_for_pnl_check fills
          - Sharpe below min_shadow_sharpe
          - drawdown beyond max_shadow_drawdown
          - max_consecutive_errors+ recorded SHADOW_RUNNER_ERROR events
          - no PnL snapshot in more than max_stale_days (stale/stuck runner)

        Two or more reasons (or a stale/error-based one) is treated as a hard
        DEGRADED signal; a single soft threshold miss is treated as WATCHLIST.
        Both block promotion to LIVE_READY (enforced independently in
        _step_live_readiness_evaluation via the strategy's lifecycle state).
        """
        dry_run = context.get("__dry_run__", False)
        t = self.shadow_decay_thresholds
        active_sessions = database.list_shadow_sessions(status="active")
        manager = ShadowSessionManager()
        mgr = AutonomousLifecycleManager()

        evaluated = 0
        degraded_ids: list[str] = []
        ok_ids: list[str] = []

        for sess in active_sessions:
            strategy_id = sess.get("strategy_id")
            if not strategy_id:
                continue
            evaluated += 1
            reasons: list[str] = []

            metrics = manager.compute_metrics(sess["session_id"])
            trades  = metrics.total_trades if metrics else 0
            sharpe  = metrics.sharpe if metrics else 0.0
            net_pnl = metrics.net_pnl if metrics else 0.0
            max_dd  = abs(metrics.max_drawdown_pct) / 100.0 if metrics else 0.0

            if trades >= t["min_trades_for_pnl_check"] and net_pnl < 0:
                reasons.append(f"shadow_net_pnl {net_pnl:.2f} < 0 after {trades} trades")
            if metrics and sharpe < t["min_shadow_sharpe"]:
                reasons.append(f"shadow_sharpe {sharpe:.2f} < min {t['min_shadow_sharpe']}")
            if max_dd > t["max_shadow_drawdown"]:
                reasons.append(f"shadow_drawdown {max_dd:.2%} > max {t['max_shadow_drawdown']:.2%}")

            error_count = database.count_candidate_events(strategy_id, "SHADOW_RUNNER_ERROR")
            hard_signal = error_count >= t["max_consecutive_errors"]
            if hard_signal:
                reasons.append(f"{error_count} shadow runner errors recorded")

            snapshots = database.get_shadow_pnl_snapshots(sess["session_id"])
            stale_days = 0
            if snapshots:
                try:
                    last_dt = parse_syd(str(snapshots[-1].get("date") or ""))
                    stale_days = (now_syd() - last_dt).days
                except ValueError:
                    stale_days = 0
            if stale_days > t["max_stale_days"]:
                reasons.append(f"no shadow snapshot in {stale_days}d (max {t['max_stale_days']})")
                hard_signal = True

            if not reasons:
                ok_ids.append(strategy_id)
                continue

            degraded_ids.append(strategy_id)
            if dry_run:
                continue

            severity = "DEGRADED" if (hard_signal or len(reasons) >= 2) else "WATCHLIST"
            if not database.event_exists_today(strategy_id, "SHADOW_DECAY_CHECK_FAILED"):
                database.save_candidate_event({
                    "candidate_id": strategy_id,
                    "event_type":   "SHADOW_DECAY_CHECK_FAILED",
                    "reason":       "; ".join(reasons),
                    "metadata":     {"reasons": reasons, "severity": severity},
                    "job_id":       job_id,
                    "dry_run":      False,
                })
                database.save_candidate_event({
                    "candidate_id": strategy_id,
                    "event_type":   "SHADOW_DEGRADATION_DETECTED",
                    "reason":       f"Shadow session flagged {severity} — blocked from live readiness",
                    "metadata":     {"reasons": reasons, "severity": severity},
                    "job_id":       job_id,
                    "dry_run":      False,
                })

            lc = database.get_lifecycle(strategy_id)
            state = (lc or {}).get("status")
            if state == StrategyLifecycleState.SHADOW.value:
                target = (
                    StrategyLifecycleState.DEGRADED if severity == "DEGRADED"
                    else StrategyLifecycleState.WATCHLIST
                )
                mgr.transition(
                    strategy_id, target, "; ".join(reasons),
                    triggered_by="autonomous_pipeline", current_state=state,
                )

        logger.info(
            "Shadow decay check: evaluated=%d degraded=%d ok=%d dry_run=%s",
            evaluated, len(degraded_ids), len(ok_ids), dry_run,
        )
        return {
            "evaluated":    evaluated,
            "degraded":     len(degraded_ids),
            "ok":           len(ok_ids),
            "degraded_ids": degraded_ids,
            "dry_run":      dry_run,
        }

    # ── Step 11: IBKR Paper Eligibility Check ─────────────────────────────────

    def _step_ibkr_paper_eligibility_check(self, job_id: str, context: dict) -> dict:
        """
        Gate SHADOW-lifecycle strategies onto the IBKR paper account. Only
        strategies not already IB_PAPER_* / LIVE_READY are (re-)evaluated —
        naturally idempotent since a passing candidate's status changes and
        is excluded from future runs' candidate pool.
        """
        dry_run = context.get("__dry_run__", False)
        shadow_lifecycles = database.get_all_lifecycles(status="shadow")

        evaluated = 0
        eligible_ids: list[str] = []
        not_eligible: list[dict] = []

        _already_progressed = {
            StrategyStatus.IB_PAPER_ELIGIBLE.value, StrategyStatus.IB_PAPER_ACTIVE.value,
            StrategyStatus.IB_PAPER_DEGRADED.value, StrategyStatus.IB_PAPER_PAUSED.value,
            StrategyStatus.LIVE_READY.value,
        }

        for lc in shadow_lifecycles:
            cid = lc.get("strategy_id")
            if not cid:
                continue
            candidate = database.get_strategy_candidate(cid)
            if not candidate or candidate.get("status") in _already_progressed:
                continue

            evaluated += 1
            qualifies, reasons = ibkr_paper_pipeline.check_eligibility(candidate)

            if qualifies:
                eligible_ids.append(cid)
                if dry_run:
                    continue
                database.set_strategy_candidate_status(cid, StrategyStatus.IB_PAPER_ELIGIBLE.value)
                if not database.event_exists_today(cid, "IBKR_PAPER_ELIGIBLE"):
                    database.save_candidate_event({
                        "candidate_id": cid, "event_type": "IBKR_PAPER_ELIGIBLE",
                        "reason": "Passed IBKR paper eligibility check",
                        "metadata": {}, "job_id": job_id, "dry_run": False,
                    })
            else:
                not_eligible.append({"id": cid, "reasons": reasons})

        logger.info(
            "IBKR paper eligibility: evaluated=%d eligible=%d dry_run=%s",
            evaluated, len(eligible_ids), dry_run,
        )
        return {
            "evaluated": evaluated, "eligible": len(eligible_ids), "eligible_ids": eligible_ids,
            "not_eligible": len(not_eligible), "dry_run": dry_run,
        }

    # ── Portfolio Allocation & Risk Check (Phase 5.0) ─────────────────────────

    def _step_portfolio_allocation_and_risk_check(self, job_id: str, context: dict) -> dict:
        """
        Runs immediately before ibkr_paper_order_generation. Three jobs:
          1. Materialize any new IBKR-paper fills from the *prior* cycle's
             sync/reconciliation into the append-only ledger (this cycle's
             own ibkr_paper_sync/ibkr_reconciliation haven't run yet).
          2. Check the portfolio-wide daily/weekly/monthly loss circuit
             breaker; if tripped, every strategy is zeroed for today with one
             shared rejection row (not one per strategy).
          3. Compute per-strategy capital allocations for the same
             IB_PAPER_ELIGIBLE/ACTIVE universe ibkr_paper_order_generation
             queries, and attach them to context for that step to consume.

        Idempotent by trading_date (allocations UPSERT, ledger entries dedupe
        by order_id/synthetic key, equity snapshot upserts by date) — safe to
        rerun the same day.

        Accepted limitation: profitability_validation runs AFTER this step in
        the same cycle (step 17 of 22), so allocation decisions here reflect
        the PRIOR day's persisted validation result, not today's. A strategy
        that fails validation today only gets hard-zeroed starting tomorrow's
        run — the same one-cycle lag live_readiness_evaluation already
        accepts for the same reason (see [[phase49_profitability_validation]]
        in project memory / that step's own docstring).

        Never places or evaluates real orders; never touches
        IBKRLiveBrokerAdapter.
        """
        dry_run = context.get("__dry_run__", False)
        trading_date = today_syd().isoformat()

        cfg = database.get_portfolio_risk_config()
        if not cfg.get("enabled", 1):
            return {
                "portfolio_allocation_checked": False,
                "strategies_allocated": 0, "strategies_zero_allocated": 0,
                "portfolio_risk_rejections": 0, "total_recommended_capital": 0.0,
                "gross_exposure_after_allocation": 0.0, "net_exposure_after_allocation": 0.0,
                "skipped": True, "skipped_reason": "portfolio risk config disabled — legacy sizing in effect",
                "dry_run": dry_run, "errors": [], "allocations_by_strategy": {},
            }

        limits = PortfolioRiskLimits.from_dict(cfg.get("limits_json") or {})
        weights = cfg.get("allocation_weights_json") or {}
        errors: list[str] = []
        rejections_written = 0

        ledger_result = {}
        if not dry_run:
            try:
                ledger_result = portfolio_ledger.materialize_new_fills(job_id, trading_date)
            except Exception as exc:
                errors.append(f"ledger_materialize: {exc}")
                logger.warning("[portfolio_allocation_and_risk_check] ledger materialization failed: %s", exc)

        try:
            halted, halt_reason = check_portfolio_circuit_breaker(limits)
        except Exception as exc:
            halted, halt_reason = False, ""
            errors.append(f"circuit_breaker_check: {exc}")

        if halted and not dry_run:
            database.save_portfolio_risk_rejection({
                "job_id": job_id, "trading_date": trading_date, "strategy_id": None,
                "stage": "preorder", "limit_type": halt_reason,
                "reason": f"portfolio circuit breaker tripped: {halt_reason}",
            })
            rejections_written += 1

        candidates = (
            database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ELIGIBLE.value, limit=200, exclude_dry_run=True)
            + database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ACTIVE.value, limit=200, exclude_dry_run=True)
        )
        strategy_ids = [c["id"] for c in candidates]

        equity, _equity_source = portfolio_ledger.resolve_current_equity()
        cash_reserve_pct = float(cfg.get("cash_reserve_pct", 0.05) or 0.05)
        total_allocatable = max(0.0, equity * (1.0 - cash_reserve_pct))

        # Best-effort regime read — a detection failure (e.g. market-data
        # fetch error) must never block allocation; it just falls back to no
        # regime adjustment, same as omitting the argument entirely.
        regime_value = None
        try:
            regime_state = RegimeDetector().detect()
            regime_value = regime_state.regime.value
            if not dry_run:
                database.save_regime_snapshot(
                    regime_state.regime.value, regime_state.confidence,
                    regime_state.method, regime_state.features, regime_state.history,
                )
        except Exception as exc:
            errors.append(f"regime_detection: {exc}")
            logger.warning("[portfolio_allocation_and_risk_check] regime detection failed: %s", exc)

        try:
            allocations = portfolio_allocator.compute_allocations(
                strategy_ids, total_allocatable, limits, trading_date,
                weights=weights, portfolio_halted=halted, halt_reason=halt_reason,
                regime=regime_value,
            )
        except Exception as exc:
            allocations = []
            errors.append(f"compute_allocations: {exc}")
            logger.exception("[portfolio_allocation_and_risk_check] allocation computation failed")

        allocations_by_strategy: dict[str, dict] = {}
        for a in allocations:
            a_dict = a.to_dict()
            allocations_by_strategy[a.strategy_id] = a_dict
            if not dry_run:
                try:
                    database.save_portfolio_allocation({**a_dict, "job_id": job_id})
                except Exception as exc:
                    errors.append(f"{a.strategy_id[:8]}: save_portfolio_allocation failed: {exc}")

        zero_n = sum(1 for a in allocations if a.hard_zero or a.recommended_capital <= 0)
        total_recommended_capital = sum(a.recommended_capital for a in allocations)

        logger.info(
            "Portfolio allocation & risk check: strategies=%d allocated=%d zero=%d "
            "total_recommended_capital=%.2f halted=%s dry_run=%s",
            len(allocations), len(allocations) - zero_n, zero_n,
            total_recommended_capital, halted, dry_run,
        )
        return {
            "portfolio_allocation_checked": True,
            "strategies_allocated": len(allocations) - zero_n,
            "strategies_zero_allocated": zero_n,
            "portfolio_risk_rejections": rejections_written,
            "total_recommended_capital": total_recommended_capital,
            "gross_exposure_after_allocation": total_recommended_capital,
            "net_exposure_after_allocation": total_recommended_capital,
            "ledger": ledger_result,
            "portfolio_halted": halted,
            "dry_run": dry_run,
            "errors": errors,
            "allocations_by_strategy": allocations_by_strategy,
            "limits": limits.to_dict(),
        }

    # ── Step 12: IBKR Paper Order Generation ──────────────────────────────────

    def _step_ibkr_paper_order_generation(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        if dry_run:
            return {
                "strategies": 0, "decisions_generated": 0, "errors": [],
                "dry_run": True, "skipped_reason": "dry_run mode — no IBKR decisions generated",
            }

        try:
            adapter, _svc = _get_ibkr_adapter_and_service()
        except Exception as exc:
            logger.warning("IBKR paper order generation skipped: %s", exc)
            return {
                "strategies": 0, "decisions_generated": 0, "errors": [],
                "skipped": True, "skipped_reason": f"IBKR not configured: {exc}",
            }

        candidates = (
            database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ELIGIBLE.value, limit=200, exclude_dry_run=True)
            + database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ACTIVE.value, limit=200, exclude_dry_run=True)
        )
        trading_date = today_syd().isoformat()
        decisions_generated = 0
        errors: list[str] = []
        allocations_by_strategy = context.get("portfolio_allocation_and_risk_check", {}).get(
            "allocations_by_strategy", {}
        )

        for candidate in candidates:
            try:
                allocation = allocations_by_strategy.get(candidate["id"])
                decisions = ibkr_paper_pipeline.generate_decisions(
                    candidate, adapter, trading_date=trading_date, allocation=allocation,
                )
                decisions_generated += sum(1 for d in decisions if d.get("status") == "generated")
            except Exception as exc:
                err = f"{candidate['id'][:8]}: {exc}"
                errors.append(err)
                logger.warning("[ibkr_paper_order_generation] %s", err)

        logger.info(
            "IBKR paper order generation: %d strategies, %d decisions generated, %d errors",
            len(candidates), decisions_generated, len(errors),
        )
        return {
            "strategies": len(candidates), "decisions_generated": decisions_generated,
            "errors": errors, "dry_run": dry_run,
        }

    # ── Step 13: IBKR Paper Order Submission ──────────────────────────────────

    def _step_ibkr_paper_order_submission(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        if dry_run:
            return {
                "submitted": 0, "evaluated": 0, "errors": [],
                "dry_run": True, "skipped_reason": "dry_run mode — no IBKR orders submitted",
            }

        try:
            adapter, svc = _get_ibkr_adapter_and_service()
        except Exception as exc:
            logger.warning("IBKR paper order submission skipped: %s", exc)
            return {
                "submitted": 0, "evaluated": 0, "errors": [],
                "skipped": True, "skipped_reason": f"IBKR not configured: {exc}",
            }

        trading_date = today_syd().isoformat()
        pending = [
            d for d in database.get_ibkr_paper_decisions(trading_date=trading_date, limit=500)
            if d.get("status") == "generated"
        ]
        submitted = 0
        errors: list[str] = []

        exposure_tracker = self._build_exposure_tracker(trading_date)
        allocations_by_strategy = context.get("portfolio_allocation_and_risk_check", {}).get(
            "allocations_by_strategy", {}
        )

        for decision in pending:
            try:
                strategy_caps = allocations_by_strategy.get(decision.get("strategy_id"))
                result = ibkr_paper_pipeline.submit_decision(
                    decision, adapter, svc, exposure_tracker=exposure_tracker, strategy_caps=strategy_caps,
                )
                if result.get("submitted"):
                    submitted += 1
                elif result.get("reason") in ("gateway_unreachable", "not_authenticated"):
                    strategy_id = decision["strategy_id"]
                    state = database.get_ibkr_paper_strategy_state(strategy_id) or {}
                    database.upsert_ibkr_paper_strategy_state(
                        strategy_id,
                        ibkr_order_error_count=int(state.get("ibkr_order_error_count", 0)) + 1,
                    )
                elif result.get("reason") == "portfolio_risk_rejected":
                    database.save_portfolio_risk_rejection({
                        "job_id": job_id, "trading_date": trading_date,
                        "strategy_id": decision.get("strategy_id"), "symbol": decision.get("symbol"),
                        "decision_id": decision.get("id"), "stage": "submission_loop",
                        "limit_type": result.get("limit_type", ""),
                        "requested_notional": float(decision.get("quantity", 0)) * float(decision.get("estimated_price", 0)),
                        "reason": result.get("detail", ""),
                    })
            except Exception as exc:
                err = f"{decision.get('strategy_id', '')[:8]}: {exc}"
                errors.append(err)
                logger.warning("[ibkr_paper_order_submission] %s", err)

        logger.info(
            "IBKR paper order submission: %d/%d submitted, %d errors",
            submitted, len(pending), len(errors),
        )
        return {
            "submitted": submitted, "evaluated": len(pending),
            "errors": errors, "dry_run": dry_run,
            **exposure_tracker.snapshot(),
        }

    @staticmethod
    def _build_exposure_tracker(trading_date: str) -> "ExposureTracker":
        """
        Seeds an ExposureTracker for this run's submission loop from the
        latest known equity plus today's already-submitted/filled orders —
        so a mid-day manual rerun doesn't reset exposure tracking to zero.
        """
        cfg = database.get_portfolio_risk_config()
        limits = PortfolioRiskLimits.from_dict(cfg.get("limits_json") or {})
        equity, _source = portfolio_ledger.resolve_current_equity()

        gross_by_symbol: dict[str, float] = {}
        gross_by_strategy: dict[str, float] = {}
        gross_total = 0.0
        net_total = 0.0
        symbols_seen: set[str] = set()

        today_orders = [
            o for o in database.get_ibkr_paper_orders(limit=1000)
            if o.get("trading_date") == trading_date and o.get("status") in ("submitted", "filled")
        ]
        decisions_by_id = {d["id"]: d for d in database.get_ibkr_paper_decisions(trading_date=trading_date, limit=1000)}
        for order in today_orders:
            dec = decisions_by_id.get(order.get("decision_id"))
            if not dec or not dec.get("order_side"):
                continue
            notional = float(dec.get("quantity", 0)) * float(dec.get("estimated_price", 0))
            symbol = order["symbol"]
            strategy_id = order["strategy_id"]
            gross_by_symbol[symbol] = gross_by_symbol.get(symbol, 0.0) + notional
            gross_by_strategy[strategy_id] = gross_by_strategy.get(strategy_id, 0.0) + notional
            gross_total += notional
            net_total += notional if dec["order_side"] == "buy" else -notional
            symbols_seen.add(symbol)

        return ExposureTracker(
            limits, starting_equity=equity,
            opening_gross_by_symbol=gross_by_symbol, opening_gross_by_strategy=gross_by_strategy,
            opening_gross_total=gross_total, opening_net_total=net_total,
            opening_positions_count=len(symbols_seen),
        )

    # ── Step 14: IBKR Paper Sync ───────────────────────────────────────────────

    def _step_ibkr_paper_sync(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        if dry_run:
            return {"synced": False, "dry_run": True, "skipped_reason": "dry_run mode"}

        try:
            adapter, _svc = _get_ibkr_adapter_and_service()
        except Exception as exc:
            logger.warning("IBKR paper sync skipped: %s", exc)
            # Still worth a health snapshot — "not configured" is itself a
            # degraded state a supervisor should track over time.
            ibkr_paper_pipeline.check_gateway_health(None, job_id=job_id)
            return {"synced": False, "skipped": True, "skipped_reason": f"IBKR not configured: {exc}"}

        health_result = ibkr_paper_pipeline.check_gateway_health(adapter, job_id=job_id)
        if health_result.get("alerted"):
            logger.warning("IBKR gateway degraded — recommendation created for job %s", job_id)

        result = ibkr_paper_pipeline.run_sync(adapter)
        logger.info("IBKR paper sync: %s", result)

        stale_result = ibkr_paper_pipeline.check_stale_orders(adapter)
        if stale_result.get("orders_cancelled"):
            logger.warning("IBKR paper sync: cancelled %d stale order(s)", stale_result["orders_cancelled"])
        result["stale_order_check"] = stale_result
        result["gateway_health"] = health_result

        return {**result, "dry_run": dry_run}

    # ── Step 15: IBKR Reconciliation ───────────────────────────────────────────

    def _step_ibkr_reconciliation(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        if dry_run:
            return {"strategies_evaluated": 0, "dry_run": True, "skipped_reason": "dry_run mode"}

        try:
            adapter, _svc = _get_ibkr_adapter_and_service()
        except Exception as exc:
            logger.warning("IBKR reconciliation skipped: %s", exc)
            return {"strategies_evaluated": 0, "skipped": True, "skipped_reason": f"IBKR not configured: {exc}"}

        from ..execution.reconciliation import ReconciliationService
        account_report = ReconciliationService().run(adapter)

        candidates = (
            database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ELIGIBLE.value, limit=200, exclude_dry_run=True)
            + database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ACTIVE.value, limit=200, exclude_dry_run=True)
        )
        clean = 0
        failed_ids: list[str] = []

        for candidate in candidates:
            cid = candidate["id"]
            result = ibkr_paper_pipeline.run_strategy_reconciliation(cid, adapter)

            if result["status"] == "ok":
                clean += 1
                if not database.event_exists_today(cid, "IBKR_RECONCILIATION_PASSED"):
                    state = database.get_ibkr_paper_strategy_state(cid) or {}
                    database.upsert_ibkr_paper_strategy_state(
                        cid,
                        ibkr_reconciliation_clean_days=int(state.get("ibkr_reconciliation_clean_days", 0)) + 1,
                    )
                    database.save_candidate_event({
                        "candidate_id": cid, "event_type": "IBKR_RECONCILIATION_PASSED",
                        "reason": "Per-strategy IBKR position reconciliation clean",
                        "metadata": {}, "job_id": job_id, "dry_run": False,
                    })
            else:
                failed_ids.append(cid)
                if candidate.get("status") != StrategyStatus.IB_PAPER_PAUSED.value:
                    database.set_strategy_candidate_status(cid, StrategyStatus.IB_PAPER_PAUSED.value)
                if not database.event_exists_today(cid, "IBKR_RECONCILIATION_FAILED"):
                    database.save_candidate_event({
                        "candidate_id": cid, "event_type": "IBKR_RECONCILIATION_FAILED",
                        "reason": "Per-strategy IBKR position mismatch detected",
                        "metadata": {"mismatches": result.get("mismatches", [])},
                        "job_id": job_id, "dry_run": False,
                    })

        logger.info(
            "IBKR reconciliation: account=%s clean=%d failed=%d",
            account_report.status, clean, len(failed_ids),
        )
        return {
            "account_status": account_report.status,
            "account_critical_count": account_report.critical_count,
            "strategies_evaluated": len(candidates), "clean": clean,
            "failed": len(failed_ids), "failed_ids": failed_ids, "dry_run": dry_run,
        }

    # ── Step 16: IBKR Paper Performance Gate ──────────────────────────────────

    def _step_ibkr_paper_performance_gate(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        candidates = (
            database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ELIGIBLE.value, limit=200, exclude_dry_run=True)
            + database.get_strategy_candidates(status=StrategyStatus.IB_PAPER_ACTIVE.value, limit=200, exclude_dry_run=True)
        )
        evaluated = 0
        passed_ids: list[str] = []
        failed_ids: list[str] = []

        for candidate in candidates:
            cid = candidate["id"]
            if (
                database.event_exists_today(cid, "IBKR_PAPER_GATE_PASSED")
                or database.event_exists_today(cid, "IBKR_PAPER_GATE_FAILED")
            ):
                continue

            evaluated += 1
            qualifies, reasons, metrics = ibkr_paper_pipeline.evaluate_performance_gate(cid)

            if dry_run:
                (passed_ids if qualifies else failed_ids).append(cid)
                continue

            if qualifies:
                passed_ids.append(cid)
                if candidate.get("status") != StrategyStatus.IB_PAPER_ACTIVE.value:
                    database.set_strategy_candidate_status(cid, StrategyStatus.IB_PAPER_ACTIVE.value)
                database.save_candidate_event({
                    "candidate_id": cid, "event_type": "IBKR_PAPER_GATE_PASSED",
                    "reason": "IBKR paper performance gate passed", "metadata": metrics,
                    "job_id": job_id, "dry_run": False,
                })
            else:
                failed_ids.append(cid)
                database.save_candidate_event({
                    "candidate_id": cid, "event_type": "IBKR_PAPER_GATE_FAILED",
                    "reason": "; ".join(reasons), "metadata": {**metrics, "reasons": reasons},
                    "job_id": job_id, "dry_run": False,
                })

        logger.info(
            "IBKR paper performance gate: evaluated=%d passed=%d failed=%d dry_run=%s",
            evaluated, len(passed_ids), len(failed_ids), dry_run,
        )
        return {
            "evaluated": evaluated, "passed": len(passed_ids), "failed": len(failed_ids),
            "passed_ids": passed_ids, "failed_ids": failed_ids, "dry_run": dry_run,
        }

    # ── Step 17: Profitability Validation (Phase 4.9) ───────────────────────────

    @staticmethod
    def _strategy_definition_from_candidate(candidate: dict) -> StrategyDefinition | None:
        """Reconstruct a StrategyDefinition from a stored strategy_candidates row for walk-forward re-simulation."""
        rules_dict = _parse_json(candidate.get("rules")) or {}
        factors_raw = _parse_json(candidate.get("factors")) or []
        try:
            factors = [FactorType(f) for f in factors_raw]
        except ValueError:
            factors = []
        risk_dict = rules_dict.get("risk") or {}
        try:
            risk = RiskRules(**{k: v for k, v in risk_dict.items() if k in RiskRules.__dataclass_fields__})
            return StrategyDefinition(
                id=candidate["id"], name=candidate.get("name", ""), universe=candidate.get("universe", ""),
                factors=factors, template=candidate.get("template", ""),
                params=_parse_json(candidate.get("params")) or {},
                rules=StrategyRules(entry=rules_dict.get("entry", []), exit=rules_dict.get("exit", []), risk=risk),
            )
        except Exception:
            logger.exception("[profitability_validation] could not reconstruct StrategyDefinition for %s", candidate.get("id"))
            return None

    def _run_walk_forward_for_candidate(self, strategy_id: str, candidate: dict) -> WalkForwardResult:
        """
        Re-simulates the strategy across rolling windows using real historical
        price data (soft-fails to insufficient_data on any download/signal
        error — never crashes the pipeline step, mirroring _step_scanner).
        """
        from ..strategy_discovery.backtest_runner import _PRICE_CACHE, download_universe_data

        strategy_def = self._strategy_definition_from_candidate(candidate)
        if strategy_def is None:
            return WalkForwardResult(strategy_id=strategy_id, insufficient_data=True,
                                      notes=["Could not reconstruct strategy definition from candidate record"])

        symbols = UNIVERSES.get(candidate.get("universe", ""), [])
        if not symbols:
            return WalkForwardResult(strategy_id=strategy_id, insufficient_data=True, notes=["Unknown universe"])

        try:
            download_universe_data(symbols)
        except Exception as exc:
            logger.warning("[profitability_validation] price download failed for %s: %s", strategy_id, exc)

        ohlcv_by_symbol = {s: _PRICE_CACHE[s] for s in symbols if _PRICE_CACHE.get(s) is not None}

        try:
            return run_walk_forward(strategy_id, strategy_def, ohlcv_by_symbol, config=self.walk_forward_config)
        except Exception as exc:
            logger.exception("[profitability_validation] walk-forward simulation failed for %s", strategy_id)
            return WalkForwardResult(strategy_id=strategy_id, insufficient_data=True,
                                      notes=[f"walk-forward error: {exc}"])

    def _step_profitability_validation(self, job_id: str, context: dict) -> dict:
        """
        Combines after-cost performance, rolling walk-forward validation, and
        overfitting risk into one pass/fail gate, evaluated for every strategy
        currently in SHADOW lifecycle (skipping ones already flagged degraded/
        watchlisted/paused/retired by an earlier stage — nothing new to learn
        there). Idempotent by (strategy_id, trading_date): a same-day rerun
        UPDATEs the existing profitability_validations row rather than
        duplicating it (see database.save_profitability_validation), while
        the PROFITABILITY_VALIDATION_PASSED/FAILED candidate events and any
        lifecycle transition are still deduplicated per day like every other
        stage.

        Never places or evaluates real orders; never touches
        IBKRLiveBrokerAdapter.
        """
        dry_run = context.get("__dry_run__", False)
        t = self.profitability_thresholds
        trading_date = today_syd().isoformat()

        shadow_sessions = database.list_shadow_sessions(status="active")
        by_strategy = {s["strategy_id"]: s for s in shadow_sessions}

        checked = 0
        passed_n = 0
        failed_n = 0
        skipped_insufficient = 0
        high_overfitting = 0

        for strategy_id in by_strategy:
            candidate = database.get_strategy_candidate(strategy_id)
            if not candidate:
                continue

            lc = database.get_lifecycle(strategy_id)
            lifecycle_state = (lc or {}).get("status")
            if lifecycle_state in (
                StrategyLifecycleState.DEGRADED.value, StrategyLifecycleState.WATCHLIST.value,
                StrategyLifecycleState.PAUSED.value, StrategyLifecycleState.RETIRED.value,
            ):
                continue

            checked += 1
            ac_result = compute_after_cost_performance(strategy_id)

            if ac_result.insufficient_data:
                skipped_insufficient += 1
                if not dry_run:
                    database.save_profitability_validation({
                        "strategy_id": strategy_id, "trading_date": trading_date,
                        "source_data_type": ac_result.source_data_type,
                        "passed": False,
                        "fail_reasons": ["insufficient_data"] + list(ac_result.notes),
                        "gross_metrics": {"gross_return": ac_result.gross_return, "gross_pnl": ac_result.gross_pnl},
                        "after_cost_metrics": ac_result.to_dict(),
                        "walk_forward_metrics": {}, "overfitting_metrics": {},
                    })
                continue

            wf_result = self._run_walk_forward_for_candidate(strategy_id, candidate)

            population = database.get_strategy_candidates(
                template=candidate.get("template"), limit=500, exclude_dry_run=True,
            )
            of_result = evaluate_overfitting_risk(candidate, population)
            if of_result.overfitting_risk_level in ("HIGH", "EXTREME"):
                high_overfitting += 1

            reasons: list[str] = []
            if ac_result.net_return_after_costs <= t["min_net_return_after_costs"]:
                reasons.append(f"net_return_after_costs {ac_result.net_return_after_costs:.4f} <= {t['min_net_return_after_costs']}")
            if ac_result.edge_after_cost_bps <= t["min_edge_after_cost_bps"]:
                reasons.append(f"edge_after_cost_bps {ac_result.edge_after_cost_bps:.2f} <= {t['min_edge_after_cost_bps']}")
            if ac_result.after_cost_sharpe < t["min_after_cost_sharpe"]:
                reasons.append(f"after_cost_sharpe {ac_result.after_cost_sharpe:.2f} < {t['min_after_cost_sharpe']}")
            if ac_result.after_cost_max_drawdown > t["max_after_cost_drawdown"]:
                reasons.append(f"after_cost_max_drawdown {ac_result.after_cost_max_drawdown:.2%} > {t['max_after_cost_drawdown']:.2%}")
            if wf_result.walk_forward_pass_rate < t["min_walk_forward_pass_rate"]:
                reasons.append(f"walk_forward_pass_rate {wf_result.walk_forward_pass_rate:.2%} < {t['min_walk_forward_pass_rate']:.2%}")
            if wf_result.number_of_valid_windows < t["min_valid_windows"]:
                reasons.append(f"number_of_valid_windows {wf_result.number_of_valid_windows} < {t['min_valid_windows']}")
            if of_result.overfitting_risk_level in ("HIGH", "EXTREME"):
                reasons.append(f"overfitting_risk_level {of_result.overfitting_risk_level}")
            if (ac_result.source_data_type == "IBKR_PAPER" and ac_result.fill_rate is not None
                    and ac_result.fill_rate < t["min_ibkr_fill_rate"]):
                reasons.append(f"fill_rate {ac_result.fill_rate:.2%} < {t['min_ibkr_fill_rate']:.2%}")
            if ac_result.rejected_order_rate is not None and ac_result.rejected_order_rate > t["max_rejected_order_rate"]:
                reasons.append(f"rejected_order_rate {ac_result.rejected_order_rate:.2%} > {t['max_rejected_order_rate']:.2%}")
            if candidate.get("status") in (
                StrategyStatus.IB_PAPER_ACTIVE.value, StrategyStatus.IB_PAPER_ELIGIBLE.value,
            ):
                unresolved = database.get_reconciliation_warnings_for_strategy(strategy_id, unresolved_only=True, limit=5)
                if unresolved:
                    reasons.append(f"{len(unresolved)} unresolved IBKR reconciliation warning(s)")

            passed = len(reasons) == 0

            if not dry_run:
                database.save_profitability_validation({
                    "strategy_id": strategy_id, "trading_date": trading_date,
                    "source_data_type": ac_result.source_data_type, "passed": passed, "fail_reasons": reasons,
                    "gross_metrics": {"gross_return": ac_result.gross_return, "gross_pnl": ac_result.gross_pnl},
                    "after_cost_metrics": ac_result.to_dict(),
                    "walk_forward_metrics": wf_result.to_dict(),
                    "overfitting_metrics": of_result.to_dict(),
                })

            if passed:
                passed_n += 1
                if not dry_run and not database.event_exists_today(strategy_id, "PROFITABILITY_VALIDATION_PASSED"):
                    database.save_candidate_event({
                        "candidate_id": strategy_id, "event_type": "PROFITABILITY_VALIDATION_PASSED",
                        "reason": "Passed after-cost, walk-forward, and overfitting checks",
                        "metadata": {
                            "edge_after_cost_bps": ac_result.edge_after_cost_bps,
                            "walk_forward_pass_rate": wf_result.walk_forward_pass_rate,
                            "overfitting_risk_level": of_result.overfitting_risk_level,
                        },
                        "job_id": job_id, "dry_run": False,
                    })
            else:
                failed_n += 1
                if dry_run:
                    continue
                if not database.event_exists_today(strategy_id, "PROFITABILITY_VALIDATION_FAILED"):
                    database.save_candidate_event({
                        "candidate_id": strategy_id, "event_type": "PROFITABILITY_VALIDATION_FAILED",
                        "reason": "; ".join(reasons), "metadata": {"reasons": reasons}, "job_id": job_id, "dry_run": False,
                    })
                    severity = (
                        "DEGRADED" if (of_result.overfitting_risk_level == "EXTREME" or len(reasons) >= 3)
                        else "WATCHLIST"
                    )
                    state = (database.get_lifecycle(strategy_id) or {}).get("status")
                    if state == StrategyLifecycleState.SHADOW.value:
                        target = (
                            StrategyLifecycleState.DEGRADED if severity == "DEGRADED"
                            else StrategyLifecycleState.WATCHLIST
                        )
                        AutonomousLifecycleManager().transition(
                            strategy_id, target, "; ".join(reasons),
                            triggered_by="autonomous_pipeline", current_state=state,
                        )

        logger.info(
            "Profitability validation: checked=%d passed=%d failed=%d "
            "skipped_insufficient_data=%d high_overfitting_risk=%d dry_run=%s",
            checked, passed_n, failed_n, skipped_insufficient, high_overfitting, dry_run,
        )
        return {
            "checked": checked, "passed": passed_n, "failed": failed_n,
            "skipped_insufficient_data": skipped_insufficient,
            "high_overfitting_risk": high_overfitting, "dry_run": dry_run,
        }

    # ── Step 18: Live Readiness Evaluation ─────────────────────────────────────

    def _build_readiness_metrics(self, candidate: dict, shadow_session: dict | None) -> dict:
        train_m = _parse_json(candidate.get("train_metrics")) or {}
        oos_m   = _parse_json(candidate.get("oos_metrics"))   or {}
        equity_curve = _parse_json(candidate.get("equity_curve")) or []

        candidate_id = candidate["id"]
        paper_sessions = database.get_paper_sessions_for_candidate(candidate_id)
        paper_sessions.sort(key=lambda s: s.get("started_at") or "", reverse=True)
        paper_sess = paper_sessions[0] if paper_sessions else {}
        paper_days = len(database.get_paper_equity_curve(paper_sess["id"])) if paper_sess.get("id") else 0

        shadow_days = shadow_sharpe = shadow_net_pnl = 0.0
        if shadow_session:
            snapshots = database.get_shadow_pnl_snapshots(shadow_session["session_id"])
            shadow_days = len(snapshots)
            metrics = ShadowSessionManager().compute_metrics(shadow_session["session_id"])
            if metrics:
                shadow_sharpe = metrics.sharpe
                shadow_net_pnl = metrics.net_pnl

        cost_engine = TransactionCostEngine()
        leg = cost_engine.compute(price=100.0, quantity=100.0, side="buy", adv_shares=0)
        round_trip_bps = 2.0 * (leg.total_cost / leg.notional * 10_000) if leg.notional else 0.0

        try:
            unresolved_violations = database.count_recent_safety_violations(hours=24)
        except Exception:
            unresolved_violations = 0

        max_dd = max(
            abs(float(paper_sess.get("max_drawdown") or 0.0)),
            abs(float(candidate.get("max_drawdown") or 0.0)),
        )
        paper_net_pnl = float(paper_sess.get("realized_pnl") or 0.0) + float(paper_sess.get("unrealized_pnl") or 0.0)
        # ShadowMetrics.net_pnl is already net of commissions/slippage — use it as the
        # cost-adjusted figure when a shadow session exists, else fall back to paper.
        cost_adjusted_net_pnl = float(shadow_net_pnl) if shadow_session else paper_net_pnl

        return {
            "is_sharpe":            float(train_m.get("sharpe") or 0.0),
            "oos_sharpe":           float(oos_m.get("sharpe") or 0.0),
            "backtest_days":        len(equity_curve),
            "paper_trading_days":   paper_days,
            "paper_net_pnl":        paper_net_pnl,
            "paper_runner_days":    paper_days,
            "shadow_days":          int(shadow_days),
            "shadow_sharpe":        float(shadow_sharpe),
            "shadow_net_pnl":       float(shadow_net_pnl),
            "round_trip_bps":       round_trip_bps,
            # KNOWN LIMITATION (must be resolved before live trading is ever
            # enabled): there is no per-strategy safety-config table yet, so
            # this reflects only that the global SafetyGuardrails singleton
            # exists (execution/safety.py), not a strategy-specific override.
            # Acceptable today only because IBKRLiveBrokerAdapter still rejects
            # every order — this stage would need to become a real per-strategy
            # check as part of any future live-broker implementation task.
            "has_safety_config":    True,
            "max_drawdown_pct":     max_dd,
            "violation_count":      unresolved_violations,
            "cost_adjusted_net_pnl": cost_adjusted_net_pnl,
            "operator_approved":    False,  # never auto-set — requires a human
            # Informational only — LiveReadinessStage's 14-stage enum is not
            # extended with a dedicated IBKR-paper stage in this PR (kept low
            # blast radius); the *gating* already happened via the IB_PAPER_PAUSED/
            # DEGRADED lifecycle-state block above and ibkr_paper_performance_gate.
            **self._ibkr_readiness_metrics(candidate["id"]),
        }

    @staticmethod
    def _ibkr_readiness_metrics(strategy_id: str) -> dict:
        state = database.get_ibkr_paper_strategy_state(strategy_id) or {}
        return {
            "ibkr_paper_days":               int(state.get("ibkr_paper_days", 0)),
            "ibkr_paper_trades":             int(state.get("ibkr_paper_trades", 0)),
            "ibkr_paper_net_pnl":            float(state.get("ibkr_paper_net_pnl", 0.0)),
            "ibkr_paper_sharpe":             float(state.get("ibkr_paper_sharpe", 0.0)),
            "ibkr_paper_max_drawdown":       float(state.get("ibkr_paper_max_drawdown", 0.0)),
            "ibkr_reconciliation_clean_days": int(state.get("ibkr_reconciliation_clean_days", 0)),
            "ibkr_order_error_count":        int(state.get("ibkr_order_error_count", 0)),
        }

    def _step_live_readiness_evaluation(self, job_id: str, context: dict) -> dict:
        """
        Run the 14-stage LiveReadinessPipeline for every strategy currently in
        shadow mode. A strategy is marked LIVE_READY once every *automated*
        stage passes — i.e. every stage except OPERATOR_SIGN_OFF, which can
        only be satisfied by a human. Reaching LIVE_READY never places a real
        order and never instantiates IBKRLiveBrokerAdapter; it only creates an
        `operator_live_signoff_required` recommendation for a human to review.

        Strategies whose lifecycle state is DEGRADED or WATCHLIST (set by
        shadow_decay_check) are blocked here unconditionally and never reach
        the LiveReadinessPipeline at all.
        """
        dry_run = context.get("__dry_run__", False)
        pipeline = LiveReadinessPipeline()

        shadow_sessions = database.list_shadow_sessions(status="active")
        by_strategy = {s["strategy_id"]: s for s in shadow_sessions}

        approved = 0
        blocked  = 0
        approved_ids: list[str] = []
        blocked_info: list[dict] = []

        for strategy_id, shadow_sess in by_strategy.items():
            candidate = database.get_strategy_candidate(strategy_id)
            if not candidate:
                continue

            # A degraded/watchlisted shadow session must never reach LIVE_READY,
            # regardless of whether shadow_decay_check ran earlier in *this*
            # pipeline invocation — checking the persisted lifecycle state here
            # (rather than only this run's context) makes the guard hold even
            # across resumed/partial jobs.
            lc = database.get_lifecycle(strategy_id)
            lifecycle_state = (lc or {}).get("status")
            if lifecycle_state in (
                StrategyLifecycleState.DEGRADED.value, StrategyLifecycleState.WATCHLIST.value,
            ):
                blocked += 1
                blocked_info.append({
                    "id": strategy_id, "blocking_stage": "shadow_decay",
                    "recommendations": [f"Shadow session is {lifecycle_state} — resolve before live-readiness re-evaluation"],
                })
                if not dry_run and not database.event_exists_today(strategy_id, "LIVE_READINESS_BLOCKED"):
                    database.save_candidate_event({
                        "candidate_id": strategy_id,
                        "event_type":   "LIVE_READINESS_BLOCKED",
                        "reason":       f"Blocked — shadow lifecycle state is {lifecycle_state}",
                        "metadata":     {"blocking_stage": "shadow_decay", "lifecycle_state": lifecycle_state},
                        "job_id":       job_id,
                        "dry_run":      False,
                    })
                continue

            # A strategy whose IBKR paper trading failed reconciliation (or was
            # otherwise flagged degraded) must never reach LIVE_READY either —
            # same defensive, persisted-state pattern as the shadow-decay guard
            # above, independent of same-run step ordering.
            candidate_status = candidate.get("status")
            if candidate_status in (
                StrategyStatus.IB_PAPER_PAUSED.value, StrategyStatus.IB_PAPER_DEGRADED.value,
            ):
                blocked += 1
                blocked_info.append({
                    "id": strategy_id, "blocking_stage": "ibkr_paper",
                    "recommendations": [f"IBKR paper status is {candidate_status} — resolve before live-readiness re-evaluation"],
                })
                if not dry_run and not database.event_exists_today(strategy_id, "LIVE_READINESS_BLOCKED"):
                    database.save_candidate_event({
                        "candidate_id": strategy_id,
                        "event_type":   "LIVE_READINESS_BLOCKED",
                        "reason":       f"Blocked — IBKR paper status is {candidate_status}",
                        "metadata":     {"blocking_stage": "ibkr_paper", "candidate_status": candidate_status},
                        "job_id":       job_id,
                        "dry_run":      False,
                    })
                continue

            # A strategy must have a *passing* profitability_validations row
            # before it can ever reach LIVE_READY — absence of a record (never
            # evaluated / insufficient data) is treated the same as a fail,
            # per the conservative "block, don't assume profitable" rule.
            profitability = database.get_latest_profitability_validation(strategy_id)
            if not profitability or not profitability.get("passed"):
                blocked += 1
                fail_reasons = (profitability or {}).get("fail_reasons") or ["no profitability_validation record"]
                blocked_info.append({
                    "id": strategy_id, "blocking_stage": "profitability_validation",
                    "recommendations": [f"Profitability validation not passed: {'; '.join(fail_reasons)}"],
                })
                if not dry_run and not database.event_exists_today(strategy_id, "LIVE_READINESS_BLOCKED"):
                    database.save_candidate_event({
                        "candidate_id": strategy_id,
                        "event_type":   "LIVE_READINESS_BLOCKED",
                        "reason":       f"Blocked — profitability validation not passed: {'; '.join(fail_reasons)}",
                        "metadata":     {"blocking_stage": "profitability_validation", "fail_reasons": fail_reasons},
                        "job_id":       job_id,
                        "dry_run":      False,
                    })
                continue

            metrics = self._build_readiness_metrics(candidate, shadow_sess)

            if dry_run:
                # Evaluate without persisting readiness stage rows for real strategies
                continue

            report = pipeline.evaluate(strategy_id, metrics)
            automated_blocking = (
                None if report.blocking_stage in (None, LiveReadinessStage.OPERATOR_SIGN_OFF)
                else report.blocking_stage
            )
            rules_approved = automated_blocking is None

            if rules_approved:
                approved += 1
                approved_ids.append(strategy_id)
                if candidate.get("status") != StrategyStatus.LIVE_READY.value:
                    database.set_strategy_candidate_status(strategy_id, StrategyStatus.LIVE_READY.value)
                if not database.event_exists_today(strategy_id, "LIVE_READY_APPROVED_BY_RULES"):
                    database.save_candidate_event({
                        "candidate_id": strategy_id,
                        "event_type":   "LIVE_READY_APPROVED_BY_RULES",
                        "reason":       "All automated live-readiness stages passed",
                        "metadata":     {"report_id": report.report_id, "overall_score": report.overall_score},
                        "job_id":       job_id,
                        "dry_run":      False,
                    })
                if not database.recommendation_exists_today(strategy_id, "operator_live_signoff_required"):
                    origin_warnings = candidate.get("filter_warnings") or []
                    if isinstance(origin_warnings, str):
                        import json as _json
                        try:
                            origin_warnings = _json.loads(origin_warnings)
                        except Exception:
                            origin_warnings = []
                    origin_had_warnings = candidate.get("candidate_classification") == "PASSED_WITH_WARNINGS"
                    database.save_autonomous_recommendation({
                        "job_id":              job_id,
                        "recommendation_type": "operator_live_signoff_required",
                        "candidate_id":        strategy_id,
                        "title":               f"Live sign-off required: {candidate.get('name', strategy_id[:8])}",
                        "reason":              (
                            "Strategy passed all automated live-readiness checks"
                            + (
                                f" — note: originally discovered with warnings ({'; '.join(origin_warnings)})"
                                if origin_had_warnings else ""
                            )
                        ),
                        "data": {
                            "report_id":               report.report_id,
                            "overall_score":           report.overall_score,
                            "origin_had_warnings":     origin_had_warnings,
                            "origin_warning_reasons":  origin_warnings,
                        },
                        "status":              "pending",
                        "dry_run":             False,
                    })
            else:
                blocked += 1
                blocked_info.append({
                    "id": strategy_id,
                    "blocking_stage": automated_blocking.value if automated_blocking else None,
                    "recommendations": report.recommendations,
                })
                database.save_candidate_event({
                    "candidate_id": strategy_id,
                    "event_type":   "LIVE_READINESS_BLOCKED",
                    "reason":       f"Blocked at {automated_blocking.value if automated_blocking else 'unknown'}",
                    "metadata":     {
                        "blocking_stage":   automated_blocking.value if automated_blocking else None,
                        "recommendations":  report.recommendations,
                        "report_id":        report.report_id,
                    },
                    "job_id":  job_id,
                    "dry_run": False,
                })

        logger.info(
            "Live readiness evaluation: approved=%d blocked=%d dry_run=%s",
            approved, blocked, dry_run,
        )
        return {
            "strategies_evaluated": len(by_strategy),
            "approved":             approved,
            "blocked":              blocked,
            "approved_ids":         approved_ids,
            "blocked_info":         blocked_info,
            "dry_run":              dry_run,
        }

    # ── Step 18: Lifecycle Transition ─────────────────────────────────────────

    def _step_lifecycle_transition(self, job_id: str, context: dict) -> dict:
        """
        Drive AutonomousLifecycleManager transitions from this run's results.

        Design note: the generic StrategyLifecycleState enum has no LIVE_READY
        state. Per the least-invasive mapping chosen for this system, a
        rule-approved live-readiness pass keeps the lifecycle at SHADOW and is
        instead surfaced via strategy_candidates.status == LIVE_READY (see
        _step_live_readiness_evaluation). This preserves the existing 10-state
        machine without touching its (validated) transition map.
        """
        dry_run = context.get("__dry_run__", False)
        if dry_run:
            return {"transitions": 0, "dry_run": True, "skipped_reason": "dry_run mode"}

        mgr = AutonomousLifecycleManager()
        transitions = 0

        # New candidates seen this run start their lifecycle as CANDIDATE
        candidate_ids = context.get("candidate_selection", {}).get("candidate_ids", [])
        for cid in candidate_ids:
            if not database.get_lifecycle(cid):
                database.upsert_lifecycle(cid, status=StrategyLifecycleState.CANDIDATE.value)

        # CANDIDATE → VALIDATING → PAPER for strategies promoted to paper this run
        promoted_ids = context.get("paper_session_creation", {}).get("promoted_ids", [])
        for cid in promoted_ids:
            lc = database.get_lifecycle(cid)
            state = (lc or {}).get("status", StrategyLifecycleState.CANDIDATE.value)
            if state == StrategyLifecycleState.CANDIDATE.value:
                mgr.transition(cid, StrategyLifecycleState.VALIDATING,
                               "Selected + scored by autonomous pipeline",
                               triggered_by="autonomous_pipeline", current_state=state)
                state = StrategyLifecycleState.VALIDATING.value
                transitions += 1
            if state == StrategyLifecycleState.VALIDATING.value:
                mgr.transition(cid, StrategyLifecycleState.PAPER,
                               "Auto-promoted to paper trading",
                               triggered_by="autonomous_pipeline", current_state=state)
                transitions += 1

        # PAPER → SHADOW for strategies that passed the paper gate this run
        gate_passed_ids = context.get("paper_performance_gate", {}).get("passed_ids", [])
        for cid in gate_passed_ids:
            lc = database.get_lifecycle(cid)
            state = (lc or {}).get("status")
            if state == StrategyLifecycleState.PAPER.value:
                mgr.transition(cid, StrategyLifecycleState.SHADOW,
                               "Paper performance gate passed",
                               triggered_by="autonomous_pipeline", current_state=state)
                transitions += 1

        # PAPER → RETIRED for strategies with 3+ recorded PAPER_GATE_FAILED / DEGRADED events
        gate_failed_ids = context.get("paper_performance_gate", {}).get("failed_ids", [])
        for cid in gate_failed_ids:
            lc = database.get_lifecycle(cid)
            state = (lc or {}).get("status")
            if state != StrategyLifecycleState.PAPER.value:
                continue
            hard_failures = database.count_candidate_events(cid, "PAPER_GATE_FAILED")
            if hard_failures >= 3:
                mgr.transition(cid, StrategyLifecycleState.RETIRED,
                               f"{hard_failures} repeated paper gate failures",
                               triggered_by="autonomous_pipeline", current_state=state)
                transitions += 1

        logger.info("Lifecycle transition: %d transition(s) applied", transitions)
        return {"transitions": transitions, "dry_run": dry_run}

    # ── Step 19: Decay Check ──────────────────────────────────────────────────

    def _step_decay_check(self, job_id: str, context: dict) -> dict:
        dry_run   = context.get("__dry_run__", False)
        sessions  = database.get_paper_sessions()
        degraded_ids: list[str] = []
        watch_ids:    list[str] = []

        for sess in sessions:
            if sess["status"] not in ("ACTIVE", "PAUSED"):
                continue
            new_degradation = check_session_degradation(sess)
            old_degradation = sess.get("degradation", "OK")

            if new_degradation != old_degradation:
                if not dry_run:
                    database.update_paper_session(
                        sess["id"],
                        {"degradation": new_degradation, "updated_at": _now()},
                    )

                candidate_id = sess.get("strategy_candidate_id")
                rec_type = "flag_decay" if new_degradation == "DEGRADED" else "flag_watch"
                if not dry_run and not database.recommendation_exists(job_id, candidate_id, rec_type):
                    database.save_autonomous_recommendation({
                        "job_id":              job_id,
                        "recommendation_type": rec_type,
                        "session_id":          sess["id"],
                        "candidate_id":        candidate_id,
                        "title":               f"Session {new_degradation}: {sess['id'][:8]}",
                        "reason":              (
                            f"total_return={sess.get('total_return',0)*100:.1f}%, "
                            f"max_dd={abs(sess.get('max_drawdown',0))*100:.1f}%, "
                            f"sharpe={sess.get('sharpe',0):.2f}"
                        ),
                        "data": {
                            "degradation":       new_degradation,
                            "prev_degradation":  old_degradation,
                            "total_return":      sess.get("total_return"),
                            "max_drawdown":      sess.get("max_drawdown"),
                            "sharpe":            sess.get("sharpe"),
                        },
                        "status":  "pending",
                        "dry_run": False,
                    })
                # Emit lifecycle event
                if candidate_id:
                    event_type = "PAPER_DEGRADED" if new_degradation == "DEGRADED" else "PAPER_WATCH"
                    database.save_candidate_event({
                        "candidate_id": candidate_id,
                        "event_type":   event_type,
                        "from_status":  old_degradation,
                        "to_status":    new_degradation,
                        "reason":       f"Degradation changed to {new_degradation}",
                        "metadata": {
                            "session_id":   sess["id"],
                            "total_return": sess.get("total_return"),
                            "max_drawdown": sess.get("max_drawdown"),
                            "sharpe":       sess.get("sharpe"),
                        },
                        "job_id":  job_id,
                        "dry_run": dry_run,
                    })

            if new_degradation == "DEGRADED":
                degraded_ids.append(sess["id"])
            elif new_degradation == "WATCH":
                watch_ids.append(sess["id"])

        logger.info(
            "Decay check: %d degraded, %d watch, dry_run=%s",
            len(degraded_ids), len(watch_ids), dry_run
        )
        return {
            "degraded_count": len(degraded_ids),
            "watch_count":    len(watch_ids),
            "degraded_ids":   degraded_ids,
            "dry_run":        dry_run,
        }

    # ── Step 20: Report Generation ────────────────────────────────────────────

    @staticmethod
    def _build_gate_failure_breakdown(
        sel_ctx: dict, promo_ctx: dict, gate_ctx: dict,
    ) -> tuple[list[dict], list[dict]]:
        """
        Flatten every stage a candidate can be filtered out at before reaching
        shadow mode — duplicate detection, the candidate promotion gate, the
        human-review-required hold, and the paper performance gate — into one
        per-strategy breakdown list plus an aggregated failure-reason summary.

        This exists so the Autonomous OS report is self-explanatory: an operator
        should never need to open backend logs or query the DB to see *why* a
        specific strategy didn't make it to shadow mode.
        """
        breakdown: list[dict] = []

        for d in sel_ctx.get("duplicate_details", []):
            breakdown.append({
                "strategy_name":    d.get("name"),
                "strategy_id":      d.get("id"),
                "stage":            "Duplicate Detection",
                "reason":           d.get("reason", "Duplicate strategy"),
                "checks":           [],
                "suggested_action": "No action needed — an economically-identical strategy was already evaluated earlier today.",
            })

        for r in promo_ctx.get("would_reject", []):
            checks = r.get("checks", [])
            breakdown.append({
                "strategy_name":    r.get("name"),
                "strategy_id":      r.get("id"),
                "stage":            "Candidate Promotion Gate",
                "reason":           "; ".join(r.get("reasons", [])),
                "checks":           checks,
                "suggested_action": checks[0]["suggested_action"] if checks else "Review rejection reasons manually.",
            })

        for r in gate_ctx.get("would_fail", []):
            checks = r.get("checks", [])
            breakdown.append({
                "strategy_name":    r.get("name"),
                "strategy_id":      r.get("id"),
                "stage":            "Paper Performance Gate",
                "reason":           "; ".join(r.get("reasons", [])),
                "checks":           checks,
                "suggested_action": checks[0]["suggested_action"] if checks else "Review rejection reasons manually.",
            })

        # Aggregate: one bucket per (stage, check label) — or per-stage fallback
        # for entries with no structured checks (duplicates / human review).
        counts: dict[str, int] = {}
        thresholds_by_cat: dict[str, str] = {}
        for entry in breakdown:
            if entry["checks"]:
                for c in entry["checks"]:
                    cat = f"{c['label']} {c['comparator']} {c['threshold']}"
                    counts[cat] = counts.get(cat, 0) + 1
            else:
                cat = entry["stage"]
                counts[cat] = counts.get(cat, 0) + 1

        failure_summary = [
            {"category": cat, "count": n}
            for cat, n in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        ]

        return breakdown, failure_summary

    def _step_report_generation(self, job_id: str, context: dict) -> dict:
        scanner_ctx  = context.get("scanner", {})
        sd_ctx       = context.get("strategy_discovery", {})
        sel_ctx      = context.get("candidate_selection", {})
        promo_ctx    = context.get("paper_session_creation", {})
        pt_ctx       = context.get("paper_trading_step", {})
        gate_ctx     = context.get("paper_performance_gate", {})
        shadow_create_ctx = context.get("shadow_session_creation", {})
        shadow_step_ctx   = context.get("shadow_trading_step", {})
        shadow_decay_ctx  = context.get("shadow_decay_check", {})
        ibkr_elig_ctx     = context.get("ibkr_paper_eligibility_check", {})
        portfolio_alloc_ctx = context.get("portfolio_allocation_and_risk_check", {})
        ibkr_gen_ctx      = context.get("ibkr_paper_order_generation", {})
        ibkr_sub_ctx      = context.get("ibkr_paper_order_submission", {})
        ibkr_sync_ctx     = context.get("ibkr_paper_sync", {})
        ibkr_recon_ctx    = context.get("ibkr_reconciliation", {})
        ibkr_gate_ctx     = context.get("ibkr_paper_performance_gate", {})
        profitability_ctx = context.get("profitability_validation", {})
        readiness_ctx     = context.get("live_readiness_evaluation", {})
        lifecycle_ctx     = context.get("lifecycle_transition", {})
        decay_ctx    = context.get("decay_check", {})

        # Gather recent recs for this job
        all_recs = database.get_autonomous_recommendations(limit=500)
        job_recs = [r for r in all_recs if r.get("job_id") == job_id]
        awaiting_signoff = len([
            r for r in job_recs
            if r.get("recommendation_type") == "operator_live_signoff_required"
            and r.get("status") == "pending"
        ])

        error_log: list[str] = []
        for step in PIPELINE_STEPS:
            steps = database.get_autonomous_job_steps(job_id)
            for s in steps:
                if s["step_name"] == step and s["status"] == "failed":
                    error_log.append(f"{step}: {s.get('error', 'unknown error')}")

        pt_errors = pt_ctx.get("errors", [])
        error_log.extend(pt_errors)
        error_log.extend(shadow_step_ctx.get("errors", []))
        error_log.extend(portfolio_alloc_ctx.get("errors", []))
        error_log.extend(ibkr_gen_ctx.get("errors", []))
        error_log.extend(ibkr_sub_ctx.get("errors", []))

        summary = {
            "pipeline_steps":        len(PIPELINE_STEPS),
            "scanner_symbols":       scanner_ctx.get("symbols_found", 0),
            "sd_run_id":             sd_ctx.get("sd_run_id"),
            "sd_generated":          sd_ctx.get("n_generated", 0),
            "sd_passed":             sd_ctx.get("n_passed", 0),
            "candidates_selected":   sel_ctx.get("selected_count", 0),
            "candidates_skipped_duplicate": sel_ctx.get("skipped_duplicate", 0),
            "candidates_promoted":   promo_ctx.get("promoted", 0),
            "candidates_flagged_with_warnings": promo_ctx.get("flagged", 0),
            "candidates_skipped":    promo_ctx.get("skipped", 0),
            "paper_sessions_stepped": pt_ctx.get("sessions_updated", 0),
            "paper_gate_passed":     gate_ctx.get("passed", 0),
            "paper_gate_failed":     gate_ctx.get("failed", 0),
            "shadow_sessions_created": shadow_create_ctx.get("sessions_created", 0),
            "shadow_sessions_updated": shadow_step_ctx.get("sessions_updated", 0),
            "shadow_sessions_degraded": shadow_decay_ctx.get("degraded", 0),
            "shadow_sessions_ok":      shadow_decay_ctx.get("ok", 0),
            "ibkr_paper_eligible":     ibkr_elig_ctx.get("eligible", 0),
            "portfolio_allocation_checked": portfolio_alloc_ctx.get("portfolio_allocation_checked", False),
            "strategies_allocated":    portfolio_alloc_ctx.get("strategies_allocated", 0),
            "strategies_zero_allocated": portfolio_alloc_ctx.get("strategies_zero_allocated", 0),
            "portfolio_risk_rejections": portfolio_alloc_ctx.get("portfolio_risk_rejections", 0),
            "total_recommended_capital": portfolio_alloc_ctx.get("total_recommended_capital", 0.0),
            "gross_exposure_after_allocation": ibkr_sub_ctx.get(
                "gross_exposure", portfolio_alloc_ctx.get("gross_exposure_after_allocation", 0.0)
            ),
            "net_exposure_after_allocation": ibkr_sub_ctx.get(
                "net_exposure", portfolio_alloc_ctx.get("net_exposure_after_allocation", 0.0)
            ),
            "ibkr_decisions_generated": ibkr_gen_ctx.get("decisions_generated", 0),
            "ibkr_orders_submitted":   ibkr_sub_ctx.get("submitted", 0),
            "ibkr_sync_ok":            bool(ibkr_sync_ctx.get("synced", False)),
            "ibkr_reconciliation_clean": ibkr_recon_ctx.get("clean", 0),
            "ibkr_reconciliation_failed": ibkr_recon_ctx.get("failed", 0),
            "ibkr_paper_gate_passed":  ibkr_gate_ctx.get("passed", 0),
            "ibkr_paper_gate_failed":  ibkr_gate_ctx.get("failed", 0),
            "profitability_checked":   profitability_ctx.get("checked", 0),
            "profitability_passed":    profitability_ctx.get("passed", 0),
            "profitability_failed":    profitability_ctx.get("failed", 0),
            "profitability_skipped_insufficient_data": profitability_ctx.get("skipped_insufficient_data", 0),
            "profitability_high_overfitting_risk":     profitability_ctx.get("high_overfitting_risk", 0),
            "live_readiness_approved": readiness_ctx.get("approved", 0),
            "live_readiness_blocked":  readiness_ctx.get("blocked", 0),
            "awaiting_operator_signoff": awaiting_signoff,
            "lifecycle_transitions":  lifecycle_ctx.get("transitions", 0),
            "degraded_sessions":     decay_ctx.get("degraded_count", 0),
            "watch_sessions":        decay_ctx.get("watch_count", 0),
            "recommendations_generated": len(job_recs),
            "dry_run":               context.get("__dry_run__", False),
        }

        gate_failure_breakdown, gate_failure_summary = self._build_gate_failure_breakdown(
            sel_ctx, promo_ctx, gate_ctx
        )

        report_id = database.save_autonomous_report({
            "job_id":                  job_id,
            "report_date":             today_syd().isoformat(),
            "candidates_tested":       sel_ctx.get("total_passed", 0),
            "candidates_promoted":     promo_ctx.get("promoted", 0),
            "paper_sessions_updated":  pt_ctx.get("sessions_updated", 0),
            "degraded_strategies":     decay_ctx.get("degraded_count", 0),
            "scanner_symbols_found":   scanner_ctx.get("symbols_found", 0),
            "recommendations_created": len(job_recs),
            "summary":                 summary,
            "error_log":               error_log,
            "dry_run":                 int(context.get("__dry_run__", False)),
            "started_at":              context.get("__started_at__", ""),
            "finished_at":             _now(),
            "runtime_seconds":         (
                (parse_syd(_now()) - parse_syd(context.get("__started_at__", _now()))).total_seconds()
                if context.get("__started_at__") else 0
            ),
            "gate_failure_breakdown":  gate_failure_breakdown,
            "gate_failure_summary":    gate_failure_summary,
        })

        logger.info(
            "Report generated: %s (%d gate failure(s) explained)",
            report_id[:8], len(gate_failure_breakdown),
        )
        return {"report_id": report_id, "summary": summary}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def _synthesize_cycle_status(latest_job: dict | None, ibkr_health: dict | None, pending_recs: list[dict]) -> str:
    """
    One sentence summarising: did the last cycle complete, is IBKR paper
    trading healthy, and is anything waiting on a human — the exact
    supervision-first framing the dashboard is built around (see
    src/app/autonomous-os/page.tsx at the repository root). Composed from
    data already computed above, not a new data source.
    """
    parts: list[str] = []

    if latest_job is None:
        parts.append("No autonomous cycle has run yet.")
    elif latest_job.get("status") == "running":
        parts.append("Autonomous cycle in progress.")
    elif latest_job.get("status") == "completed":
        parts.append("Autonomous cycle completed.")
    elif latest_job.get("status") == "failed":
        parts.append(f"Last autonomous cycle failed: {latest_job.get('error') or 'unknown error'}.")
    else:
        parts.append(f"Last autonomous cycle finished with status '{latest_job.get('status')}'.")

    if ibkr_health is None:
        parts.append("IBKR paper trading has not been checked yet.")
    elif ibkr_health.get("reachable") and ibkr_health.get("authenticated"):
        parts.append("IBKR paper trading healthy.")
    else:
        parts.append("IBKR paper trading degraded — no orders can be submitted.")

    gateway_alerts = [r for r in pending_recs if r.get("recommendation_type") == "ibkr_gateway_degraded"]
    other_pending = [r for r in pending_recs if r.get("recommendation_type") != "ibkr_gateway_degraded"]

    if gateway_alerts:
        parts.append(f"{len(gateway_alerts)} gateway alert(s) need review.")
    if other_pending:
        parts.append(f"{len(other_pending)} recommendation(s) awaiting review.")
    if not gateway_alerts and not other_pending:
        parts.append("No policy exceptions. No action required.")

    return " ".join(parts)


# ── Module-level convenience ──────────────────────────────────────────────────

_orchestrator = PipelineOrchestrator()


def get_orchestrator() -> PipelineOrchestrator:
    return _orchestrator


def get_pipeline_status() -> dict:
    return _orchestrator.get_status()


def set_running_job_id(job_id: str | None) -> None:
    global _running_job_id
    _running_job_id = job_id
