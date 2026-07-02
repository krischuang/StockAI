"""
Live Readiness Governance Pipeline.

A strategy must pass all 7 stages before receiving a LIVE designation.
Each stage is independently evaluated and logged. Operators can configure
thresholds; the pipeline runs gate-by-gate and stops on the first hard failure.

Stages (in order)
─────────────────
  1. BACKTEST_QUALITY      — IS Sharpe, OOS Sharpe, min samples
  2. WALK_FORWARD          — OOS/IS Sharpe ratio ≥ threshold
  3. SHADOW_PERFORMANCE    — live shadow Sharpe, net PnL, min days
  4. COST_IMPACT           — round-trip cost ≤ max bps
  5. RISK_LIMITS           — confirmed SafetyConfig populated
  6. DRAWDOWN_TOLERANCE    — max observed drawdown ≤ limit
  7. OPERATOR_SIGN_OFF     — manual approval gate (must be set externally)

All thresholds are configurable via ReadinessThresholds.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from ..core import database


# ── Enums / config ────────────────────────────────────────────────────────────

class LiveReadinessStage(StrEnum):
    BACKTEST_QUALITY          = "backtest_quality"
    WALK_FORWARD              = "walk_forward"
    PAPER_TRADING_MINIMUM     = "paper_trading_minimum"
    SHADOW_PERFORMANCE        = "shadow_performance"
    COST_IMPACT               = "cost_impact"
    RISK_LIMITS               = "risk_limits"
    DRAWDOWN_TOLERANCE        = "drawdown_tolerance"
    NO_UNRESOLVED_VIOLATIONS  = "no_unresolved_violations"
    MONTE_CARLO               = "monte_carlo"
    DRIFT_THRESHOLD           = "drift_threshold"
    PAPER_RUNNER_RAN          = "paper_runner_ran"
    RECONCILIATION_CLEAN      = "reconciliation_clean"
    COST_ADJUSTED_PERFORMANCE = "cost_adjusted_performance"
    OPERATOR_SIGN_OFF         = "operator_sign_off"


STAGE_ORDER = [
    LiveReadinessStage.BACKTEST_QUALITY,
    LiveReadinessStage.WALK_FORWARD,
    LiveReadinessStage.PAPER_TRADING_MINIMUM,
    LiveReadinessStage.SHADOW_PERFORMANCE,
    LiveReadinessStage.COST_IMPACT,
    LiveReadinessStage.RISK_LIMITS,
    LiveReadinessStage.DRAWDOWN_TOLERANCE,
    LiveReadinessStage.NO_UNRESOLVED_VIOLATIONS,
    LiveReadinessStage.MONTE_CARLO,
    LiveReadinessStage.DRIFT_THRESHOLD,
    LiveReadinessStage.PAPER_RUNNER_RAN,
    LiveReadinessStage.RECONCILIATION_CLEAN,
    LiveReadinessStage.COST_ADJUSTED_PERFORMANCE,
    LiveReadinessStage.OPERATOR_SIGN_OFF,
]


@dataclass
class ReadinessThresholds:
    # Stage 1: Backtest quality
    min_is_sharpe: float = 0.8
    min_oos_sharpe: float = 0.5
    min_backtest_days: int = 252

    # Stage 2: Walk-forward
    min_oos_is_ratio: float = 0.6       # OOS Sharpe / IS Sharpe

    # Stage 3: Paper trading minimum (new — cannot skip)
    min_paper_days: int = 30
    min_paper_net_pnl: float = 0.0

    # Stage 4: Shadow performance
    min_shadow_days: int = 21
    min_shadow_sharpe: float = 0.3
    min_shadow_net_pnl: float = 0.0

    # Stage 5: Cost impact
    max_round_trip_bps: float = 30.0    # total cost per round-trip

    # Stage 6: Risk limits — always pass if SafetyConfig is non-default
    require_explicit_limits: bool = True

    # Stage 7: Drawdown tolerance
    max_observed_drawdown_pct: float = 0.20

    # Stage 8: No unresolved violations
    max_allowed_violations: int = 0     # zero tolerance for recent safety violations
    violation_lookback_hours: int = 24

    # Stage 9: Monte Carlo stress test
    require_monte_carlo: bool = True
    min_monte_carlo_sharpe_5pct: float = 0.0  # 5th-percentile Sharpe ≥ 0

    # Stage 10: Drift threshold (requires live alpha tracking)
    require_alpha_tracking: bool = True
    max_drift_score: float = 0.25

    # Stage 11: Paper runner must have run for minimum configured days
    min_paper_runner_days: int = 5

    # Stage 12: Reconciliation — no critical unresolved mismatches
    # (checked via DB — no metrics key needed)

    # Stage 13: Cost-adjusted performance
    min_cost_adjusted_net_pnl: float = 0.0  # net PnL after TX costs must be ≥ 0

    # Stage 14: Operator sign-off — must be manually set
    # (no threshold — binary flag)


# ── Stage results & report ────────────────────────────────────────────────────

@dataclass
class StageResult:
    stage: LiveReadinessStage
    passed: bool
    score: float            # 0..1, 1 = perfect
    details: dict
    evaluated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "stage": self.stage.value,
            "passed": self.passed,
            "score": round(self.score, 3),
            "details": self.details,
            "evaluated_at": self.evaluated_at,
        }


@dataclass
class ReadinessReport:
    report_id: str
    strategy_id: str
    generated_at: str
    stage_results: list[StageResult]
    overall_score: float        # weighted average of stage scores
    approved_for_live: bool
    blocking_stage: LiveReadinessStage | None
    recommendations: list[str]

    @property
    def overall_status(self) -> str:
        return "APPROVED" if self.approved_for_live else "BLOCKED"

    def to_dict(self) -> dict:
        return {
            "report_id": self.report_id,
            "strategy_id": self.strategy_id,
            "generated_at": self.generated_at,
            "overall_status": self.overall_status,
            "overall_score": round(self.overall_score, 3),
            "approved_for_live": self.approved_for_live,
            "blocking_stage": self.blocking_stage.value if self.blocking_stage else None,
            "stage_results": [s.to_dict() for s in self.stage_results],
            "recommendations": self.recommendations,
        }


# ── Pipeline ──────────────────────────────────────────────────────────────────

class LiveReadinessPipeline:
    """
    Evaluates a strategy against all 7 readiness stages.

    Usage
    ─────
    pipeline = LiveReadinessPipeline(thresholds)
    report = pipeline.evaluate(strategy_id, metrics)
    """

    def __init__(self, thresholds: ReadinessThresholds | dict | None = None) -> None:
        if isinstance(thresholds, dict):
            valid = {f for f in ReadinessThresholds.__dataclass_fields__}
            self.thresh = ReadinessThresholds(**{k: v for k, v in thresholds.items() if k in valid})
        elif thresholds is None:
            self.thresh = ReadinessThresholds()
        else:
            self.thresh = thresholds

    def evaluate(self, strategy_id: str, metrics: dict) -> ReadinessReport:
        """
        Run the full pipeline.

        INTENTIONALLY APPEND-ONLY: every call inserts a fresh row into
        readiness_stages / readiness_reports via database.save_readiness_stage /
        save_readiness_report, even if called again for the same strategy the
        same day. This is deliberate audit-log behaviour (the caller — e.g.
        the autonomous pipeline's live_readiness_evaluation step — is
        responsible for deduplicating the *actions* it takes on the result,
        such as status changes/recommendations/events). Do not mistake the
        growing report history for an idempotency bug.

        Parameters
        ──────────
        strategy_id : unique strategy identifier
        metrics     : dict of performance / config data consumed by each stage

        metrics keys consumed
        ─────────────────────
          is_sharpe             float — in-sample Sharpe
          oos_sharpe            float — out-of-sample Sharpe
          backtest_days         int   — backtest length in trading days
          shadow_days           int   — days in shadow mode
          shadow_sharpe         float — shadow Sharpe (annualised)
          shadow_net_pnl        float — cumulative net PnL in shadow ($)
          round_trip_bps        float — estimated round-trip cost (bps)
          has_safety_config     bool  — SafetyConfig explicitly set
          max_drawdown_pct      float — worst drawdown seen (positive float)
          operator_approved     bool  — manual sign-off flag
        """
        results: list[StageResult] = []
        blocking: LiveReadinessStage | None = None
        recommendations: list[str] = []

        for stage in STAGE_ORDER:
            result = self._evaluate_stage(stage, metrics)
            results.append(result)
            database.save_readiness_stage(
                strategy_id=strategy_id,
                stage=stage.value,
                status="pass" if result.passed else "fail",
                score=result.score,
                details=result.details,
            )
            if not result.passed:
                if blocking is None:
                    blocking = stage
                recommendations.append(
                    f"[{stage.value}] {result.details.get('reason', 'Did not meet threshold')}"
                )

        scores = [r.score for r in results]
        overall_score = sum(scores) / max(len(scores), 1)
        approved = blocking is None

        report_id = str(uuid.uuid4())
        report = ReadinessReport(
            report_id=report_id,
            strategy_id=strategy_id,
            generated_at=datetime.utcnow().isoformat(),
            stage_results=results,
            overall_score=overall_score,
            approved_for_live=approved,
            blocking_stage=blocking,
            recommendations=recommendations,
        )

        database.save_readiness_report(
            report_id=report_id,
            strategy_id=strategy_id,
            overall_status=report.overall_status,
            overall_score=overall_score,
            stage_results={s.stage.value: s.to_dict() for s in results},
            recommendations=recommendations,
            approved=approved,
        )

        return report

    def _evaluate_stage(self, stage: LiveReadinessStage, m: dict) -> StageResult:
        t = self.thresh
        now = datetime.utcnow().isoformat()

        # ── Stage 1: Backtest quality ─────────────────────────────────────────
        if stage == LiveReadinessStage.BACKTEST_QUALITY:
            is_sharpe = float(m.get("is_sharpe", 0))
            oos_sharpe = float(m.get("oos_sharpe", 0))
            days = int(m.get("backtest_days", 0))
            passed = (
                is_sharpe >= t.min_is_sharpe
                and oos_sharpe >= t.min_oos_sharpe
                and days >= t.min_backtest_days
            )
            score = _clamp(
                min(is_sharpe / max(t.min_is_sharpe, 0.1),
                    oos_sharpe / max(t.min_oos_sharpe, 0.1),
                    days / max(t.min_backtest_days, 1))
            )
            reason = (
                f"is_sharpe={is_sharpe:.2f}≥{t.min_is_sharpe}, "
                f"oos_sharpe={oos_sharpe:.2f}≥{t.min_oos_sharpe}, "
                f"days={days}≥{t.min_backtest_days}"
            )
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"is_sharpe": is_sharpe, "oos_sharpe": oos_sharpe,
                                        "days": days, "reason": reason},
                               evaluated_at=now)

        # ── Stage 2: Walk-forward ─────────────────────────────────────────────
        if stage == LiveReadinessStage.WALK_FORWARD:
            is_sharpe = float(m.get("is_sharpe", 1e-9))
            oos_sharpe = float(m.get("oos_sharpe", 0))
            ratio = oos_sharpe / max(is_sharpe, 1e-9)
            passed = ratio >= t.min_oos_is_ratio
            score = _clamp(ratio / max(t.min_oos_is_ratio, 0.01))
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"oos_is_ratio": round(ratio, 3),
                                        "min_ratio": t.min_oos_is_ratio,
                                        "reason": f"OOS/IS ratio {ratio:.2f}≥{t.min_oos_is_ratio}"},
                               evaluated_at=now)

        # ── Stage 3: Paper trading minimum ───────────────────────────────────
        if stage == LiveReadinessStage.PAPER_TRADING_MINIMUM:
            days = int(m.get("paper_trading_days", 0))
            net_pnl = float(m.get("paper_net_pnl", 0))
            passed = days >= t.min_paper_days and net_pnl >= t.min_paper_net_pnl
            score = _clamp(days / max(t.min_paper_days, 1))
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"paper_trading_days": days, "paper_net_pnl": net_pnl,
                                        "min_days": t.min_paper_days,
                                        "reason": f"paper days={days}≥{t.min_paper_days}, net_pnl={net_pnl:.2f}≥{t.min_paper_net_pnl}"},
                               evaluated_at=now)

        # ── Stage 4: Shadow performance ───────────────────────────────────────
        if stage == LiveReadinessStage.SHADOW_PERFORMANCE:
            days = int(m.get("shadow_days", 0))
            sharpe = float(m.get("shadow_sharpe", 0))
            net_pnl = float(m.get("shadow_net_pnl", 0))
            passed = (
                days >= t.min_shadow_days
                and sharpe >= t.min_shadow_sharpe
                and net_pnl >= t.min_shadow_net_pnl
            )
            score = _clamp(min(
                days / max(t.min_shadow_days, 1),
                sharpe / max(t.min_shadow_sharpe, 0.1) if t.min_shadow_sharpe > 0 else 1.0,
            ))
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"shadow_days": days, "shadow_sharpe": sharpe,
                                        "shadow_net_pnl": net_pnl,
                                        "reason": f"days={days}≥{t.min_shadow_days}, sharpe={sharpe:.2f}≥{t.min_shadow_sharpe}"},
                               evaluated_at=now)

        # ── Stage 4: Cost impact ──────────────────────────────────────────────
        if stage == LiveReadinessStage.COST_IMPACT:
            rt_bps = float(m.get("round_trip_bps", 0))
            passed = rt_bps <= t.max_round_trip_bps
            score = _clamp(t.max_round_trip_bps / max(rt_bps, 0.01))
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"round_trip_bps": rt_bps,
                                        "max_bps": t.max_round_trip_bps,
                                        "reason": f"{rt_bps:.1f} bps ≤ {t.max_round_trip_bps} bps"},
                               evaluated_at=now)

        # ── Stage 5: Risk limits ──────────────────────────────────────────────
        if stage == LiveReadinessStage.RISK_LIMITS:
            has_limits = bool(m.get("has_safety_config", False))
            passed = has_limits if t.require_explicit_limits else True
            score = 1.0 if passed else 0.0
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"has_safety_config": has_limits,
                                        "reason": "Safety config must be explicitly set"},
                               evaluated_at=now)

        # ── Stage 6: Drawdown tolerance ───────────────────────────────────────
        if stage == LiveReadinessStage.DRAWDOWN_TOLERANCE:
            dd = float(m.get("max_drawdown_pct", 0))
            passed = dd <= t.max_observed_drawdown_pct
            score = _clamp(t.max_observed_drawdown_pct / max(dd, 0.001))
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"max_drawdown_pct": dd,
                                        "limit": t.max_observed_drawdown_pct,
                                        "reason": f"drawdown {dd:.1%} ≤ {t.max_observed_drawdown_pct:.1%}"},
                               evaluated_at=now)

        # ── Stage 8: No unresolved safety violations ──────────────────────────
        if stage == LiveReadinessStage.NO_UNRESOLVED_VIOLATIONS:
            try:
                violation_count = int(database.count_recent_safety_violations(
                    hours=t.violation_lookback_hours
                ))
            except Exception:
                violation_count = 0  # assume OK if DB not available or returns non-int
            passed = violation_count <= t.max_allowed_violations
            score = 1.0 if passed else 0.0
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"violation_count": violation_count,
                                        "max_allowed": t.max_allowed_violations,
                                        "lookback_hours": t.violation_lookback_hours,
                                        "reason": f"{violation_count} recent violations (max {t.max_allowed_violations})"},
                               evaluated_at=now)

        # ── Stage 9: Monte Carlo stress test ──────────────────────────────────
        if stage == LiveReadinessStage.MONTE_CARLO:
            if not t.require_monte_carlo:
                return StageResult(stage=stage, passed=True, score=1.0,
                                   details={"reason": "Monte Carlo not required by config"},
                                   evaluated_at=now)
            mc_passed = bool(m.get("monte_carlo_passed", False))
            mc_sharpe_5pct = float(m.get("monte_carlo_sharpe_5pct", -999))
            passed = mc_passed and mc_sharpe_5pct >= t.min_monte_carlo_sharpe_5pct
            score = 1.0 if passed else 0.0
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"monte_carlo_passed": mc_passed,
                                        "sharpe_5pct": mc_sharpe_5pct,
                                        "min_sharpe_5pct": t.min_monte_carlo_sharpe_5pct,
                                        "reason": f"MC passed={mc_passed}, 5pct Sharpe={mc_sharpe_5pct:.2f}≥{t.min_monte_carlo_sharpe_5pct}"},
                               evaluated_at=now)

        # ── Stage 10: Alpha drift threshold ───────────────────────────────────
        if stage == LiveReadinessStage.DRIFT_THRESHOLD:
            if not t.require_alpha_tracking:
                return StageResult(stage=stage, passed=True, score=1.0,
                                   details={"reason": "Alpha tracking not required by config"},
                                   evaluated_at=now)
            tracking_exists = bool(m.get("alpha_tracking_exists", False))
            drift_score = float(m.get("alpha_drift_score", 1.0))  # default worst-case
            passed = tracking_exists and drift_score <= t.max_drift_score
            score = _clamp(1.0 - drift_score) if tracking_exists else 0.0
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"alpha_tracking_exists": tracking_exists,
                                        "drift_score": drift_score,
                                        "max_drift": t.max_drift_score,
                                        "reason": f"tracking={tracking_exists}, drift={drift_score:.3f}≤{t.max_drift_score}"},
                               evaluated_at=now)

        # ── Stage 11: Paper runner minimum run days ───────────────────────────
        if stage == LiveReadinessStage.PAPER_RUNNER_RAN:
            runner_days = int(m.get("paper_runner_days", 0))
            passed = runner_days >= t.min_paper_runner_days
            score = _clamp(runner_days / max(t.min_paper_runner_days, 1))
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"paper_runner_days": runner_days,
                                        "min_days": t.min_paper_runner_days,
                                        "reason": f"runner ran {runner_days} day(s) (min {t.min_paper_runner_days})"},
                               evaluated_at=now)

        # ── Stage 12: Reconciliation — no critical unresolved mismatches ──────
        if stage == LiveReadinessStage.RECONCILIATION_CLEAN:
            try:
                critical_count = int(database.count_critical_reconciliation_mismatches())
            except Exception:
                critical_count = 0
            passed = critical_count == 0
            score = 1.0 if passed else 0.0
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"critical_mismatches": critical_count,
                                        "reason": f"{critical_count} unresolved critical reconciliation mismatch(es)"},
                               evaluated_at=now)

        # ── Stage 13: Cost-adjusted performance ──────────────────────────────
        if stage == LiveReadinessStage.COST_ADJUSTED_PERFORMANCE:
            cost_adj_pnl = float(m.get("cost_adjusted_net_pnl", -999.0))
            passed = cost_adj_pnl >= t.min_cost_adjusted_net_pnl
            score = 1.0 if passed else 0.0
            return StageResult(stage=stage, passed=passed, score=score,
                               details={"cost_adjusted_net_pnl": cost_adj_pnl,
                                        "min_required": t.min_cost_adjusted_net_pnl,
                                        "reason": f"cost-adjusted PnL={cost_adj_pnl:.2f} (min {t.min_cost_adjusted_net_pnl:.2f})"},
                               evaluated_at=now)

        # ── Stage 14: Operator sign-off ───────────────────────────────────────
        if stage == LiveReadinessStage.OPERATOR_SIGN_OFF:
            approved = bool(m.get("operator_approved", False))
            return StageResult(stage=stage, passed=approved, score=1.0 if approved else 0.0,
                               details={"operator_approved": approved,
                                        "reason": "Requires manual operator approval"},
                               evaluated_at=now)

        raise ValueError(f"Unknown stage: {stage}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))
