"""
Alpha Factory API.

Provides read access to the factor/operator registry and the full alpha
lifecycle management (list, filter, lifecycle transitions, decay summary).

Endpoints
─────────
  GET  /api/factory/registry               → full factor & operator registry
  GET  /api/factory/registry/factors       → factor list with metadata
  GET  /api/factory/registry/operators     → operator list with metadata
  GET  /api/factory/alphas                 → paginated alpha registry
  GET  /api/factory/alphas/{id}            → single alpha detail
  POST /api/factory/alphas/{id}/lifecycle  → manual lifecycle transition
  GET  /api/factory/lifecycle/summary      → counts by state
  GET  /api/factory/decay/watchlist        → WATCHLIST alphas
  GET  /api/factory/decay/degraded         → DEGRADED alphas
  GET  /api/factory/decay/retired          → RETIRED alphas (recent)
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..alpha_engine.lifecycle import AlphaLifecycleState, LifecycleManager
from ..core import database
from ..factors.registry import REGISTRY

router = APIRouter(prefix="/api/factory", tags=["alpha-factory"])

_lifecycle_mgr = LifecycleManager()


# ── Registry endpoints ────────────────────────────────────────────────────────

@router.get("/registry")
def get_registry() -> dict:
    return REGISTRY.describe()


@router.get("/registry/factors")
def get_factors(category: str | None = None) -> dict:
    from ..factors.registry import FactorCategory
    if category:
        try:
            cat = FactorCategory(category)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Unknown category: {category}")
        factors = REGISTRY.factors_by_category(cat)
    else:
        factors = REGISTRY.all_factors()

    return {
        "count": len(factors),
        "factors": [
            {
                "name": f.name,
                "category": f.category.value,
                "description": f.description,
                "windows": f.windows,
                "is_cross_sectional": f.is_cross_sectional,
                "unit": f.unit,
            }
            for f in factors
        ],
    }


@router.get("/registry/operators")
def get_operators() -> dict:
    ops = REGISTRY.all_operators()
    return {
        "count": len(ops),
        "operators": [
            {
                "name": o.name,
                "description": o.description,
                "arity": o.arity,
                "windows": o.windows,
                "cost": o.cost,
            }
            for o in ops
        ],
    }


# ── Alpha registry endpoints ──────────────────────────────────────────────────

@router.get("/alphas")
def list_alphas(
    status: str | None = None,
    universe: str | None = None,
    limit: int = 100,
    min_score: float | None = None,
) -> dict:
    alphas = database.get_alpha_candidates(universe=universe, status=status, limit=limit)
    if min_score is not None:
        alphas = [a for a in alphas if (a.get("quality_score") or 0) >= min_score]
    return {
        "count": len(alphas),
        "alphas": alphas,
    }


@router.get("/alphas/{alpha_id}")
def get_alpha(alpha_id: str) -> dict:
    alpha = database.get_alpha_candidate(alpha_id)
    if not alpha:
        raise HTTPException(status_code=404, detail=f"Alpha {alpha_id} not found")

    backtest = database.get_alpha_backtest_result(alpha_id)
    transitions = database.get_lifecycle_transitions(alpha_id) if hasattr(database, "get_lifecycle_transitions") else []

    return {
        "alpha": alpha,
        "backtest": backtest,
        "lifecycle_history": transitions,
    }


# ── Lifecycle endpoints ───────────────────────────────────────────────────────

class LifecycleRequest(BaseModel):
    new_state: str
    reason: str = "manual override"


@router.post("/alphas/{alpha_id}/lifecycle")
def update_lifecycle(alpha_id: str, body: LifecycleRequest) -> dict:
    try:
        new_state = AlphaLifecycleState(body.new_state)
    except ValueError:
        valid = [s.value for s in AlphaLifecycleState]
        raise HTTPException(status_code=400, detail=f"Invalid state. Valid: {valid}")

    alpha = database.get_alpha_candidate(alpha_id)
    if not alpha:
        raise HTTPException(status_code=404, detail=f"Alpha {alpha_id} not found")

    database.update_alpha_status(alpha_id, new_state.value)
    database.log_lifecycle_transition(
        strategy_id=alpha_id,
        from_status=alpha.get("status", "unknown"),
        to_status=new_state.value,
        reason=body.reason,
    )
    return {
        "alpha_id": alpha_id,
        "from_state": alpha.get("status"),
        "to_state": new_state.value,
        "reason": body.reason,
    }


@router.get("/lifecycle/summary")
def lifecycle_summary() -> dict:
    counts: dict[str, int] = {}
    for state in AlphaLifecycleState:
        alphas = database.get_alpha_candidates(status=state.value, limit=10_000)
        counts[state.value] = len(alphas)
    total = sum(counts.values())
    return {"total": total, "by_state": counts}


# ── Decay dashboard endpoints ─────────────────────────────────────────────────

@router.get("/decay/watchlist")
def get_watchlist(limit: int = 50) -> dict:
    alphas = database.get_alpha_candidates(status=AlphaLifecycleState.WATCHLIST.value, limit=limit)
    return {"count": len(alphas), "alphas": alphas}


@router.get("/decay/degraded")
def get_degraded(limit: int = 50) -> dict:
    alphas = database.get_alpha_candidates(status=AlphaLifecycleState.DEGRADED.value, limit=limit)
    return {"count": len(alphas), "alphas": alphas}


@router.get("/decay/retired")
def get_retired(limit: int = 50) -> dict:
    alphas = database.get_alpha_candidates(status=AlphaLifecycleState.RETIRED.value, limit=limit)
    return {"count": len(alphas), "alphas": alphas}


# ── Regime routing shortcut ───────────────────────────────────────────────────

@router.get("/regime/active-strategies")
def regime_active_strategies() -> dict:
    """Return strategies recommended for the current market regime."""
    try:
        from ..regime.detector import RegimeDetector
        from ..regime.router import RegimeRouter
        detector = RegimeDetector()
        regime = detector.detect()
        regime_router = RegimeRouter()
        routing = regime_router.get_routing(regime.regime_type)
        return {
            "current_regime": regime.to_dict(),
            "routing": routing.__dict__ if hasattr(routing, "__dict__") else str(routing),
        }
    except Exception as e:
        return {"error": str(e), "current_regime": None, "routing": None}
