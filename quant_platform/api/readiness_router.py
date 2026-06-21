"""
Live Readiness Governance Pipeline API.

Endpoints
─────────
  POST /api/readiness/evaluate/{strategy_id}  → run full pipeline
  GET  /api/readiness/reports/{strategy_id}   → report history
  GET  /api/readiness/stages/{strategy_id}    → stage log
  GET  /api/readiness/thresholds              → current thresholds
  POST /api/readiness/thresholds              → update thresholds
  POST /api/readiness/approve/{strategy_id}   → set operator_approved = true
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database
from ..execution.readiness import LiveReadinessPipeline, ReadinessThresholds

router = APIRouter(prefix="/api/readiness", tags=["readiness"])

# Shared pipeline instance (thresholds updated in-place)
_pipeline = LiveReadinessPipeline()

# Per-strategy operator approvals (in-memory; persisted via metrics dict)
_operator_approvals: dict[str, bool] = {}


# ── Thresholds ────────────────────────────────────────────────────────────────

@router.get("/thresholds")
def get_thresholds() -> dict:
    t = _pipeline.thresh
    return {k: getattr(t, k) for k in t.__dataclass_fields__}


class ThresholdUpdate(BaseModel):
    min_is_sharpe: float | None = None
    min_oos_sharpe: float | None = None
    min_backtest_days: int | None = None
    min_oos_is_ratio: float | None = None
    min_shadow_days: int | None = None
    min_shadow_sharpe: float | None = None
    min_shadow_net_pnl: float | None = None
    max_round_trip_bps: float | None = None
    require_explicit_limits: bool | None = None
    max_observed_drawdown_pct: float | None = None


@router.post("/thresholds")
def update_thresholds(body: ThresholdUpdate) -> dict:
    t = _pipeline.thresh
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(t, field, value)
    return {"status": "updated", "thresholds": get_thresholds()}


# ── Evaluate ──────────────────────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    is_sharpe: float = 0.0
    oos_sharpe: float = 0.0
    backtest_days: int = 0
    shadow_days: int = 0
    shadow_sharpe: float = 0.0
    shadow_net_pnl: float = 0.0
    round_trip_bps: float = 0.0
    has_safety_config: bool = False
    max_drawdown_pct: float = 0.0


@router.post("/evaluate/{strategy_id}")
def evaluate(strategy_id: str, body: EvaluateRequest) -> dict:
    metrics = body.model_dump()
    metrics["operator_approved"] = _operator_approvals.get(strategy_id, False)
    report = _pipeline.evaluate(strategy_id=strategy_id, metrics=metrics)
    return report.to_dict()


# ── Operator approval ─────────────────────────────────────────────────────────

class ApprovalRequest(BaseModel):
    approved: bool = True
    notes: str = ""


@router.post("/approve/{strategy_id}")
def set_approval(strategy_id: str, body: ApprovalRequest) -> dict:
    _operator_approvals[strategy_id] = body.approved
    return {
        "strategy_id": strategy_id,
        "operator_approved": body.approved,
        "notes": body.notes,
    }


# ── History ───────────────────────────────────────────────────────────────────

@router.get("/reports/{strategy_id}")
def get_reports(strategy_id: str, limit: int = 10) -> dict:
    reports = database.get_readiness_reports(strategy_id, limit=limit)
    return {"strategy_id": strategy_id, "count": len(reports), "reports": reports}


@router.get("/stages/{strategy_id}")
def get_stages(strategy_id: str) -> dict:
    stages = database.get_readiness_stages(strategy_id)
    return {"strategy_id": strategy_id, "count": len(stages), "stages": stages}
