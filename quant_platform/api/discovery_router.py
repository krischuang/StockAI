"""P1 + P2 — Factor Discovery & Walk-Forward Cluster API."""

import asyncio
import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from ..core import database
from ..factor_discovery.engine import FactorDiscoveryEngine
from ..research.walk_forward_cluster import WalkForwardClusterValidator, REGIME_PERIODS

logger = logging.getLogger(__name__)

discovery_router = APIRouter(prefix="/api/discovery", tags=["Factor Discovery"])

_active_jobs: dict[str, asyncio.Task] = {}


class DiscoverRequest(BaseModel):
    universe: list[str] | None = None
    n_alphas: int = 200
    lookback_days: int = 756
    top_n: int = 10
    rebalance_freq: str = "W"
    min_ranking_score: float = 0.30


@discovery_router.post("/run")
async def run_discovery(req: DiscoverRequest, background_tasks: BackgroundTasks):
    """Start a factor discovery cycle. Returns job_id immediately."""
    engine = FactorDiscoveryEngine(
        universe=req.universe,
        lookback_days=req.lookback_days,
        top_n=req.top_n,
        rebalance_freq=req.rebalance_freq,
        min_ranking_score=req.min_ranking_score,
    )
    job_id_holder: dict = {}

    async def _run():
        job = await engine.run_cycle(n_alphas=req.n_alphas)
        job_id_holder["job_id"] = job.job_id

    task = asyncio.create_task(engine.run_cycle(n_alphas=req.n_alphas))
    return {"status": "started", "message": f"Discovery cycle queued for {req.n_alphas} alphas"}


@discovery_router.get("/jobs")
def list_discovery_jobs(limit: int = 20):
    """List recent discovery cycles."""
    return database.get_discovery_jobs(limit=limit)


@discovery_router.get("/alphas")
def list_alphas(
    status: str | None = None,
    limit: int = 100,
):
    """List discovered alpha candidates."""
    return database.get_alpha_candidates(status=status, limit=limit)


@discovery_router.get("/alphas/{alpha_id}")
def get_alpha(alpha_id: str):
    """Get full detail for a single alpha."""
    alpha = database.get_alpha_candidate(alpha_id)
    if not alpha:
        raise HTTPException(status_code=404, detail="Alpha not found")
    return alpha


@discovery_router.get("/regime-periods")
def list_regime_periods():
    """List all defined historical regime periods used in cluster validation."""
    return [
        {"label": label, "start": start, "end": end, "regime_type": rtype}
        for label, start, end, rtype in REGIME_PERIODS
    ]
