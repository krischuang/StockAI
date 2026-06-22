"""Strategy Discovery API — generate, backtest, filter, rank, and surface candidates."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database
from ..strategy_discovery.definitions import (
    DEFAULT_FILTER_CONFIG,
    DEFAULT_RANKING_WEIGHTS,
    PERIODS,
    UNIVERSES,
    StrategyStatus,
)
from ..strategy_discovery.pipeline import StrategyDiscoveryPipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/strategy-discovery", tags=["Strategy Discovery"])

_active_runs: dict[str, asyncio.Task] = {}


# ── Request / Response models ──────────────────────────────────────────────────

class RunRequest(BaseModel):
    n_strategies:    int              = 100
    universes:       list[str] | None = None
    templates:       list[str] | None = None
    filter_config:   dict | None      = None
    ranking_weights: dict | None      = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/run")
async def start_discovery(req: RunRequest):
    """Start a strategy discovery run.  Returns run_id immediately."""
    run_id = str(uuid.uuid4())
    cfg = {
        "n_strategies":    req.n_strategies,
        "universes":       req.universes,
        "templates":       req.templates,
        "filter_config":   req.filter_config or DEFAULT_FILTER_CONFIG,
        "ranking_weights": req.ranking_weights or DEFAULT_RANKING_WEIGHTS,
    }
    database.create_sd_run(run_id=run_id, config=json.dumps(cfg))

    pipeline = StrategyDiscoveryPipeline(
        filter_config=req.filter_config,
        ranking_weights=req.ranking_weights,
    )
    task = asyncio.create_task(
        pipeline.run(
            run_id=run_id,
            n_strategies=req.n_strategies,
            universes=req.universes,
            templates=req.templates,
        )
    )
    _active_runs[run_id] = task

    return {
        "run_id":  run_id,
        "status":  "started",
        "message": (
            f"Strategy discovery started — up to {req.n_strategies} candidates "
            f"across {req.universes or list(UNIVERSES.keys())}"
        ),
    }


@router.get("/runs")
def list_runs(limit: int = 20):
    """List recent discovery runs."""
    return database.get_sd_runs(limit=limit)


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    """Get status and summary of a specific run."""
    rows = database.get_sd_runs(limit=500)
    for r in rows:
        if r["id"] == run_id:
            return r
    raise HTTPException(status_code=404, detail="Run not found")


@router.get("/candidates")
def list_candidates(
    run_id:           str | None = None,
    status:           str | None = None,
    universe:         str | None = None,
    template:         str | None = None,
    passed_only:      bool       = False,
    include_dry_run:  bool       = False,
    limit:            int        = 200,
    offset:           int        = 0,
):
    """List strategy candidates. Excludes dry-run candidates by default."""
    return database.get_strategy_candidates(
        run_id=run_id,
        status=status,
        universe=universe,
        template=template,
        passed_only=passed_only,
        exclude_dry_run=not include_dry_run,
        limit=limit,
        offset=offset,
    )


@router.get("/candidates/{candidate_id}")
def get_candidate(candidate_id: str):
    """Full detail for one candidate."""
    row = database.get_strategy_candidate(candidate_id)
    if not row:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return row


@router.get("/top")
def get_top_strategies(n: int = 10, run_id: str | None = None, include_dry_run: bool = False):
    """Return top-N ranked strategies. Excludes dry-run candidates by default."""
    return database.get_top_strategy_candidates(n=n, run_id=run_id, exclude_dry_run=not include_dry_run)


@router.put("/candidates/{candidate_id}/status")
def update_status(candidate_id: str, status: str):
    """Manually advance a candidate's lifecycle status."""
    valid = [s.value for s in StrategyStatus]
    if status not in valid:
        raise HTTPException(400, f"Invalid status. Valid values: {valid}")
    database.set_strategy_candidate_status(candidate_id, status)
    return {"id": candidate_id, "status": status}


@router.get("/stats")
def get_stats(run_id: str | None = None):
    """Summary stats for the latest (or specified) run."""
    return database.get_sd_stats(run_id=run_id)


@router.get("/config")
def get_config():
    """Return default filter/ranking config and available universe info."""
    return {
        "default_filter_config":   DEFAULT_FILTER_CONFIG,
        "default_ranking_weights": DEFAULT_RANKING_WEIGHTS,
        "available_universes":     list(UNIVERSES.keys()),
        "universe_sizes":          {k: len(v) for k, v in UNIVERSES.items()},
        "periods":                 {
            p: {"start": s, "end": e}
            for p, (s, e) in PERIODS.items()
        },
        "available_statuses": [s.value for s in StrategyStatus],
    }
