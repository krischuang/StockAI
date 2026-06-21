"""P5 — Autonomous Research Agent API."""

import asyncio
import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from ..autonomous.research_loop import (
    AutonomousResearchAgent,
    get_loop_status,
    launch_background_loop,
)
from ..autonomous.decay_detector import AlphaDecayDetector
from ..core import database

logger = logging.getLogger(__name__)

autonomous_router = APIRouter(prefix="/api/autonomous", tags=["Autonomous Agent"])


class LoopConfig(BaseModel):
    alphas_per_cycle: int = 100
    cycle_interval_hours: float = 24.0
    universe: list[str] | None = None
    auto_retire: bool = False
    regime_method: str = "rule_based"


class SingleCycleRequest(BaseModel):
    alphas_per_cycle: int = 50
    universe: list[str] | None = None
    auto_retire: bool = False


@autonomous_router.get("/status")
def agent_status():
    """Return the current status of the autonomous research loop."""
    return get_loop_status()


@autonomous_router.post("/start")
async def start_loop(cfg: LoopConfig, background_tasks: BackgroundTasks):
    """Start the continuous research loop as a background task."""
    status = get_loop_status()
    if status["running"]:
        return {"status": "already_running", "message": "Research loop is already active"}

    background_tasks.add_task(
        launch_background_loop,
        universe=cfg.universe,
        alphas_per_cycle=cfg.alphas_per_cycle,
        cycle_interval_hours=cfg.cycle_interval_hours,
    )
    return {
        "status": "started",
        "alphas_per_cycle": cfg.alphas_per_cycle,
        "cycle_interval_hours": cfg.cycle_interval_hours,
    }


@autonomous_router.post("/stop")
def stop_loop():
    """Signal the research loop to stop after the current cycle."""
    agent = AutonomousResearchAgent()
    agent.stop_loop()
    return {"status": "stop_requested"}


@autonomous_router.post("/run-cycle")
async def run_single_cycle(req: SingleCycleRequest, background_tasks: BackgroundTasks):
    """Trigger a single research cycle (non-blocking)."""
    async def _run():
        agent = AutonomousResearchAgent(
            universe=req.universe,
            alphas_per_cycle=req.alphas_per_cycle,
            auto_retire=req.auto_retire,
        )
        await agent.run_single_cycle()

    background_tasks.add_task(_run)
    return {
        "status": "cycle_started",
        "alphas_per_cycle": req.alphas_per_cycle,
        "message": "Single research cycle launched in background",
    }


@autonomous_router.get("/reports")
def list_reports(limit: int = 20):
    """List recent automated research reports."""
    return database.get_research_reports(limit=limit)


@autonomous_router.get("/reports/{report_id}")
def get_report(report_id: str):
    """Get a specific research report by ID."""
    reports = database.get_research_reports(limit=200)
    for r in reports:
        if r.get("id") == report_id:
            return r
    raise HTTPException(status_code=404, detail="Report not found")


@autonomous_router.post("/decay-check")
def run_decay_check(auto_retire: bool = False):
    """Manually trigger alpha decay detection across all accepted/live alphas."""
    detector = AlphaDecayDetector(auto_retire=auto_retire)
    report = detector.run()
    return report.to_dict()


@autonomous_router.get("/decay-signals")
def get_decay_signals():
    """Return recent decay signals from the last decay check."""
    detector = AlphaDecayDetector()
    report = detector.run()
    return {
        "n_checked": report.n_checked,
        "n_healthy": report.n_healthy,
        "n_warning": report.n_warning,
        "n_critical": report.n_critical,
        "signals": [
            {
                "alpha_id": s.alpha_id,
                "signal_type": s.signal_type,
                "severity": s.severity,
                "metric_name": s.metric_name,
                "current_value": round(s.current_value, 4),
                "threshold": round(s.threshold, 4),
                "recommendation": s.recommendation,
            }
            for s in report.signals
        ],
    }
