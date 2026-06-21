"""Portfolio Rebalancing API — /api/rebalance"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..portfolio.rebalancer import (
    PortfolioRebalancer,
    RebalancerConfig,
    RebalanceTrigger,
)
from ..portfolio.allocator import StrategyProfile
from ..core import database

router = APIRouter(prefix="/api/rebalance", tags=["rebalance"])


class TriggerCheckRequest(BaseModel):
    current_weights: dict[str, float]
    portfolio_vol: float = 0.0
    regime_changed: bool = False
    current_sharpes: dict[str, float] | None = None
    baseline_sharpes: dict[str, float] | None = None
    config: dict | None = None


class BuildPlanRequest(BaseModel):
    profiles: list[dict]
    current_weights: dict[str, float]
    trigger: str = "schedule_based"
    total_capital: float = 1_000_000.0
    config: dict | None = None


class ApplyPlanRequest(BaseModel):
    plan: dict
    approved_by: str = "operator"


@router.post("/check-triggers")
def check_triggers(req: TriggerCheckRequest):
    rb = PortfolioRebalancer(config=req.config)
    triggers = rb.check_triggers(
        current_weights=req.current_weights,
        portfolio_vol=req.portfolio_vol,
        regime_changed=req.regime_changed,
        current_sharpes=req.current_sharpes,
        baseline_sharpes=req.baseline_sharpes,
    )
    return {"triggers": [t.value for t in triggers]}


@router.post("/plan")
def build_plan(req: BuildPlanRequest):
    try:
        profiles = [StrategyProfile(**p) for p in req.profiles]
    except Exception as e:
        raise HTTPException(422, str(e))

    try:
        trigger = RebalanceTrigger(req.trigger)
    except ValueError:
        raise HTTPException(422, f"Unknown trigger: {req.trigger}")

    rb = PortfolioRebalancer(config=req.config, total_capital=req.total_capital)
    plan = rb.build_plan(profiles, req.current_weights, trigger)
    if not plan:
        return {"plan": None, "message": "No rebalancing needed"}
    return plan.to_dict()


@router.post("/apply")
def apply_plan(req: ApplyPlanRequest):
    from ..portfolio.rebalancer import RebalancePlan, RebalanceTrigger, StrategyAdjustment, RebalanceAction

    # Rebuild minimal plan object for persistence
    try:
        trigger = RebalanceTrigger(req.plan.get("trigger", "schedule_based"))
        adjustments = [
            StrategyAdjustment(
                strategy_id=a["strategy_id"],
                action=RebalanceAction(a["action"]),
                current_weight=a.get("current_weight", 0),
                target_weight=a.get("target_weight", 0),
                weight_delta=a.get("weight_delta", 0),
                current_capital=a.get("current_capital", 0),
                target_capital=a.get("target_capital", 0),
                reason=a.get("reason", ""),
            )
            for a in req.plan.get("adjustments", [])
        ]
        plan = RebalancePlan(
            trigger=trigger,
            triggered_at=req.plan.get("triggered_at", ""),
            current_weights=req.plan.get("current_weights", {}),
            target_weights=req.plan.get("target_weights", {}),
            adjustments=adjustments,
            total_turnover=req.plan.get("total_turnover", 0),
            estimated_cost=req.plan.get("estimated_cost", 0),
            net_improvement=req.plan.get("net_improvement", 0),
            requires_approval=req.plan.get("requires_approval", False),
            metadata=req.plan.get("metadata", {}),
        )
    except Exception as e:
        raise HTTPException(422, str(e))

    rb = PortfolioRebalancer()
    result = rb.apply(plan, approved_by=req.approved_by)
    return result


@router.get("/history")
def rebalance_history(limit: int = 20):
    return database.get_rebalance_history(limit=limit)


@router.get("/config/defaults")
def default_config():
    cfg = RebalancerConfig()
    return {f: getattr(cfg, f) for f in cfg.__dataclass_fields__}
