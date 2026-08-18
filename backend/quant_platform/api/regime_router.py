"""P3 — Market Regime Detection API."""

import logging

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from ..core import database
from ..regime.detector import RegimeDetector, RegimeType
from ..regime.router import RegimeRouter

logger = logging.getLogger(__name__)

regime_router = APIRouter(prefix="/api/regime", tags=["Market Regime"])

_detector = RegimeDetector(method="rule_based")
_router   = RegimeRouter()


@regime_router.get("/current")
def get_current_regime(
    method: str = Query("rule_based", description="rule_based | hmm | clustering | ml"),
    refresh: bool = False,
):
    """Detect and return the current market regime."""
    if method not in RegimeDetector.METHODS:
        raise HTTPException(status_code=400,
                            detail=f"Unknown method. Choose from {RegimeDetector.METHODS}")
    detector = RegimeDetector(method=method)
    state = detector.detect(refresh=refresh)

    # Persist snapshot
    database.save_regime_snapshot(
        regime=state.regime.value,
        confidence=state.confidence,
        method=state.method,
        features=state.features,
        history=state.history,
    )
    return state.to_dict()


@regime_router.get("/all-methods")
def compare_regime_methods():
    """Run all four detection methods and return a comparison + consensus."""
    detector = RegimeDetector(method="rule_based")
    return detector.detect_all_methods()


@regime_router.get("/history")
def get_regime_history(days: int = 30):
    """Return recent regime snapshots from the database."""
    return database.get_regime_history(days=days)


@regime_router.get("/routing")
def get_regime_routing(regime: str | None = None):
    """Return strategy routing for the given regime (or current regime if omitted)."""
    if regime is None:
        state = _detector.detect()
        regime_type = state.regime
    else:
        try:
            regime_type = RegimeType(regime)
        except ValueError:
            raise HTTPException(status_code=400,
                                detail=f"Unknown regime '{regime}'. Valid: {[r.value for r in RegimeType]}")

    return _router.describe(regime_type)


@regime_router.get("/routing/all")
def get_all_regime_routings():
    """Return the full regime → strategy routing map."""
    return _router.all_mappings()


class RoutingUpdateRequest(BaseModel):
    regime: str
    primary_strategies: list[str] | None = None
    secondary_strategies: list[str] | None = None
    excluded_strategies: list[str] | None = None
    rationale: str | None = None


@regime_router.put("/routing")
def update_routing(req: RoutingUpdateRequest):
    """Update strategy routing for a given regime."""
    try:
        regime_type = RegimeType(req.regime)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown regime: {req.regime}")

    _router.update_mapping(
        regime=regime_type,
        primary=req.primary_strategies,
        secondary=req.secondary_strategies,
        excluded=req.excluded_strategies,
        rationale=req.rationale,
    )
    return {"status": "updated", "regime": req.regime}


@regime_router.get("/history-chart")
def get_regime_history_chart(days: int = 252):
    """Return daily regime classifications for charting (rule-based)."""
    detector = RegimeDetector(method="rule_based")
    df = detector.get_history_df(days=days)
    if df.empty:
        return []
    return df.to_dict(orient="records")
