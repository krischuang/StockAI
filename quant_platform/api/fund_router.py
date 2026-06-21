"""Fund Overview API — /api/fund"""

from fastapi import APIRouter
from pydantic import BaseModel

from ..core import database
from ..governance.framework import get_framework

router = APIRouter(prefix="/api/fund", tags=["fund"])


# ── Snapshots ─────────────────────────────────────────────────────────────────

@router.get("/snapshot/latest")
def latest_snapshot():
    snap = database.get_latest_fund_snapshot()
    return snap or {}


@router.get("/snapshot/history")
def snapshot_history(limit: int = 90):
    return database.get_fund_history(limit=limit)


class SnapshotRequest(BaseModel):
    total_capital: float
    nav: float
    daily_pnl: float = 0.0
    cumulative_return: float = 0.0
    portfolio_vol: float = 0.0
    portfolio_sharpe: float = 0.0
    max_drawdown: float = 0.0
    n_strategies: int = 0
    n_active: int = 0
    snapshot_date: str = ""
    metadata: dict = {}


@router.post("/snapshot")
def save_snapshot(req: SnapshotRequest):
    from datetime import datetime
    snap = req.dict()
    snap["governance_mode"] = get_framework().mode.value
    if not snap.get("snapshot_date"):
        snap["snapshot_date"] = datetime.utcnow().date().isoformat()
    database.save_fund_snapshot(snap)
    return {"saved": True, "snapshot_date": snap["snapshot_date"]}


# ── Portfolio overview ─────────────────────────────────────────────────────────

@router.get("/overview")
def fund_overview():
    """Aggregate view combining latest snapshot, allocation, and lifecycle counts."""
    snap = database.get_latest_fund_snapshot() or {}
    allocation = database.get_latest_strategy_allocation() or {}
    lifecycles = database.get_all_lifecycles()

    state_counts: dict[str, int] = {}
    for lc in lifecycles:
        s = lc.get("status", "unknown")
        state_counts[s] = state_counts.get(s, 0) + 1

    return {
        "fund": snap,
        "governance_mode": get_framework().mode.value,
        "allocation": {
            "method": allocation.get("method"),
            "total_capital": allocation.get("total_capital"),
            "updated_at": allocation.get("created_at"),
        },
        "strategy_counts": state_counts,
        "total_strategies": len(lifecycles),
    }


# ── Rebalance history ─────────────────────────────────────────────────────────

@router.get("/rebalances")
def rebalance_history(limit: int = 20):
    return database.get_rebalance_history(limit=limit)


# ── Governance summary ────────────────────────────────────────────────────────

@router.get("/governance-summary")
def governance_summary():
    fw = get_framework()
    pending = fw.pending_items()
    recent = database.get_governance_items(limit=20)
    return {
        "mode": fw.mode.value,
        "pending_count": len(pending),
        "recent_actions": recent,
    }
