"""Governance & Approval API — /api/governance"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..governance.framework import (
    ActionType,
    GovernanceMode,
    get_framework,
)
from ..governance.lifecycle_manager import (
    AutonomousLifecycleManager,
    StrategyLifecycleState,
)
from ..core import database

router = APIRouter(prefix="/api/governance", tags=["governance"])

_lifecycle_manager = AutonomousLifecycleManager()


# ── Mode ──────────────────────────────────────────────────────────────────────

@router.get("/mode")
def get_mode():
    fw = get_framework()
    return {"mode": fw.mode.value}


class SetModeRequest(BaseModel):
    mode: str
    changed_by: str = "operator"


@router.post("/mode")
def set_mode(req: SetModeRequest):
    try:
        GovernanceMode(req.mode)
    except ValueError:
        raise HTTPException(422, f"Unknown mode: {req.mode}. Valid: {[m.value for m in GovernanceMode]}")
    get_framework().set_mode(req.mode, req.changed_by)
    return {"mode": req.mode, "changed_by": req.changed_by}


# ── Approval queue ────────────────────────────────────────────────────────────

@router.get("/queue")
def pending_queue():
    fw = get_framework()
    return [item.to_dict() for item in fw.pending_items()]


@router.get("/queue/recent")
def recent_items(limit: int = 50):
    return database.get_governance_items(limit=limit)


class ReviewRequest(BaseModel):
    reviewed_by: str
    notes: str = ""


@router.post("/queue/{item_id}/approve")
def approve_item(item_id: str, req: ReviewRequest):
    fw = get_framework()
    item = fw.approve(item_id, req.reviewed_by, req.notes)
    if not item:
        raise HTTPException(404, f"Item {item_id} not found")
    return item.to_dict()


@router.post("/queue/{item_id}/reject")
def reject_item(item_id: str, req: ReviewRequest):
    fw = get_framework()
    item = fw.reject(item_id, req.reviewed_by, req.notes)
    if not item:
        raise HTTPException(404, f"Item {item_id} not found")
    return item.to_dict()


# ── Lifecycle ─────────────────────────────────────────────────────────────────

@router.get("/lifecycle")
def list_lifecycles(status: str | None = None):
    return database.get_all_lifecycles(status=status)


@router.get("/lifecycle/{strategy_id}")
def get_lifecycle(strategy_id: str):
    lc = database.get_lifecycle(strategy_id)
    if not lc:
        raise HTTPException(404, f"No lifecycle for {strategy_id}")
    history = database.get_lifecycle_history(strategy_id)
    return {"lifecycle": lc, "history": history}


class TransitionRequest(BaseModel):
    to_state: str
    reason: str
    triggered_by: str = "operator"


@router.post("/lifecycle/{strategy_id}/transition")
def force_transition(strategy_id: str, req: TransitionRequest):
    try:
        StrategyLifecycleState(req.to_state)
    except ValueError:
        valid = [s.value for s in StrategyLifecycleState]
        raise HTTPException(422, f"Unknown state: {req.to_state}. Valid: {valid}")

    event = _lifecycle_manager.transition(
        strategy_id=strategy_id,
        to_state=req.to_state,
        reason=req.reason,
        triggered_by=req.triggered_by,
    )
    if not event:
        raise HTTPException(422, "Transition not allowed from current state")
    return event.to_dict()


@router.post("/lifecycle/evaluate-all")
def evaluate_all_lifecycles():
    events = _lifecycle_manager.evaluate_all()
    return {"events": [e.to_dict() for e in events], "n_transitions": len(events)}


# ── Action types ──────────────────────────────────────────────────────────────

@router.get("/action-types")
def action_types():
    from ..governance.framework import _SEMI_AUTO_ACTIONS, _FULL_AUTO_ACTIONS, _ALWAYS_MANUAL
    return {
        "all": [a.value for a in ActionType],
        "semi_auto": [a.value for a in _SEMI_AUTO_ACTIONS],
        "fully_auto": [a.value for a in _FULL_AUTO_ACTIONS],
        "always_manual": [a.value for a in _ALWAYS_MANUAL],
    }
