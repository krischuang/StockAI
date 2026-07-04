"""
Phase 4 — Autonomous OS API Router.

Endpoints
---------
GET  /api/autonomous-os/status
POST /api/autonomous-os/run-once
POST /api/autonomous-os/resume
GET  /api/autonomous-os/jobs
GET  /api/autonomous-os/jobs/{id}
GET  /api/autonomous-os/report/latest
GET  /api/autonomous-os/recommendations
POST /api/autonomous-os/recommendations/{id}/approve
POST /api/autonomous-os/recommendations/{id}/reject
GET  /api/autonomous-os/schedule
PUT  /api/autonomous-os/schedule
POST /api/autonomous-os/schedule/trigger-now
POST /api/autonomous-os/schedule/enable
POST /api/autonomous-os/schedule/disable
GET  /api/autonomous-os/candidates/{id}/timeline
GET  /api/autonomous-os/candidates/{id}/profitability
GET  /api/autonomous-os/config/thresholds  (existing, enhanced)
PUT  /api/autonomous-os/config/thresholds
GET  /api/autonomous-os/config/thresholds/history
GET  /api/autonomous-os/reports/{id}

Safety guarantees
-----------------
  - No live trading
  - No WorkerAI
  - No automatic code changes
  - Stops at paper trading / manual governance approval
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel
from typing import Optional

from ..core.timeutils import now_syd_iso
from ..autonomous.orchestrator import (
    DEFAULT_N_STRATEGIES,
    DEFAULT_THRESHOLDS,
    PIPELINE_STEPS,
    PipelineOrchestrator,
    compute_suspicion_score,
    check_promotion_thresholds,
    get_pipeline_status,
    set_running_job_id,
)
from ..core import database
from ..autonomous.scheduler import get_scheduler

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/autonomous-os", tags=["Autonomous OS"])

_background_task: asyncio.Task | None = None


# ── Request models ────────────────────────────────────────────────────────────

class RunOnceRequest(BaseModel):
    n_strategies:            int   = DEFAULT_N_STRATEGIES
    min_oos_sharpe:          float = DEFAULT_THRESHOLDS["min_oos_sharpe"]
    max_drawdown:            float = DEFAULT_THRESHOLDS["max_drawdown"]
    min_profit_factor:       float = DEFAULT_THRESHOLDS["min_profit_factor"]
    max_profit_factor_cap:   float = DEFAULT_THRESHOLDS["max_profit_factor_cap"]
    min_trades:              int   = DEFAULT_THRESHOLDS["min_trades"]
    max_val_oos_degradation: float = DEFAULT_THRESHOLDS["max_val_oos_degradation"]
    max_suspicion_score:     float = DEFAULT_THRESHOLDS["max_suspicion_score"]


class ResumeRequest(BaseModel):
    job_id: str


class ReviewRequest(BaseModel):
    reviewed_by: str = "human"
    note: str = ""


class ScheduleUpdateRequest(BaseModel):
    enabled:          Optional[int]   = None  # 0 or 1
    schedule_time:    Optional[str]   = None  # "HH:MM" 24-hour UTC
    allow_weekends:   Optional[int]   = None  # 0 or 1
    dry_run_default:  Optional[int]   = None  # 0 or 1
    max_runtime_minutes: Optional[int] = None
    n_strategies_default: Optional[int] = None


class ThresholdUpdateRequest(BaseModel):
    min_oos_sharpe:          Optional[float] = None
    max_drawdown:            Optional[float] = None
    min_profit_factor:       Optional[float] = None
    max_profit_factor_cap:   Optional[float] = None
    min_trades:              Optional[int]   = None
    max_val_oos_degradation: Optional[float] = None
    max_suspicion_score:     Optional[float] = None
    changed_by:              str             = "api"
    reason:                  str             = ""


class TriggerNowRequest(BaseModel):
    dry_run: bool = False


# ── Helper ────────────────────────────────────────────────────────────────────

def _thresholds_from_request(req: RunOnceRequest) -> dict:
    return {
        "min_oos_sharpe":           req.min_oos_sharpe,
        "max_drawdown":             req.max_drawdown,
        "min_profit_factor":        req.min_profit_factor,
        "max_profit_factor_cap":    req.max_profit_factor_cap,
        "min_trades":               req.min_trades,
        "max_val_oos_degradation":  req.max_val_oos_degradation,
        "max_suspicion_score":      req.max_suspicion_score,
    }


def _report_to_markdown(report: dict) -> str:
    """Render a daily report dict as a markdown string."""
    lines: list[str] = []
    lines.append(f"# Autonomous OS Daily Report")
    lines.append(f"")
    lines.append(f"**Date:** {report.get('report_date', 'N/A')}")
    lines.append(f"**Job ID:** `{report.get('job_id', 'N/A')}`")
    lines.append(f"**Status:** {report.get('status', 'N/A')}")
    if report.get('dry_run'):
        lines.append(f"**Mode:** DRY RUN — no side effects applied")
    lines.append(f"**Runtime:** {report.get('runtime_seconds', 0):.0f}s")
    lines.append(f"")
    lines.append(f"## Summary")
    lines.append(f"")

    summary = {}
    if report.get("summary"):
        try:
            summary = json.loads(report["summary"]) if isinstance(report["summary"], str) else report["summary"]
        except Exception:
            summary = {}

    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    for k, v in summary.items():
        lines.append(f"| {k.replace('_', ' ').title()} | {v} |")

    def _load_list(field: str) -> list:
        raw = report.get(field)
        if not raw:
            return []
        try:
            return json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            return []

    gate_failure_summary   = _load_list("gate_failure_summary")
    gate_failure_breakdown = _load_list("gate_failure_breakdown")

    if gate_failure_summary or gate_failure_breakdown:
        lines.append(f"")
        lines.append(f"## Gate Failure Breakdown")
        lines.append(f"")
        lines.append(
            f"Every strategy filtered out before reaching shadow mode this run "
            f"({len(gate_failure_breakdown)} total), and why."
        )
        lines.append(f"")

        if gate_failure_summary:
            lines.append(f"**Failure summary:**")
            lines.append(f"")
            for s in gate_failure_summary:
                lines.append(f"- {s.get('count')} failed because **{s.get('category')}**")
            lines.append(f"")

        if gate_failure_breakdown:
            lines.append(f"| Strategy | Stage | Reason | Suggested Action |")
            lines.append(f"|----------|-------|--------|-------------------|")
            for entry in gate_failure_breakdown:
                name   = entry.get("strategy_name", "?")
                stage  = entry.get("stage", "?")
                reason = (entry.get("reason") or "").replace("|", "\\|")
                action = (entry.get("suggested_action") or "").replace("|", "\\|")
                lines.append(f"| {name} | {stage} | {reason} | {action} |")

    lines.append(f"")
    lines.append(f"## Pipeline Steps")
    lines.append(f"")
    steps = report.get("steps", [])
    if steps:
        for step in steps:
            status_icon = "✅" if step.get("status") == "completed" else "❌" if step.get("status") == "failed" else "⏭"
            lines.append(f"- {status_icon} **{step.get('step_name', '?')}** — {step.get('status', '?')}")
    else:
        lines.append(f"_No step data available_")

    lines.append(f"")
    lines.append(f"---")
    lines.append(f"_Generated by Autonomous OS Pipeline_")
    return "\n".join(lines)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/status")
def get_status():
    """Return current pipeline status and latest job/report summary."""
    return get_pipeline_status()


@router.post("/run-once")
async def run_once(req: RunOnceRequest, background_tasks: BackgroundTasks, dry_run: bool = False):
    """
    Trigger a full pipeline run in the background.
    Returns immediately with the job_id.
    """
    status = get_pipeline_status()
    if status.get("is_running"):
        raise HTTPException(
            409,
            f"A pipeline run is already in progress (job "
            f"{status['running_job_id'][:8]})",
        )

    thresholds = _thresholds_from_request(req)
    orchestrator = PipelineOrchestrator(
        thresholds=thresholds,
        n_strategies=req.n_strategies,
        dry_run=dry_run,
    )

    # Pre-create the job so we can return job_id immediately
    job_id = database.create_autonomous_job(
        config=json.dumps({"thresholds": thresholds, "n_strategies": req.n_strategies, "dry_run": dry_run})
    )
    set_running_job_id(job_id)
    database.update_autonomous_job(job_id, status="running")

    async def _run():
        try:
            await _execute_pipeline(orchestrator, job_id)
        except Exception as exc:
            logger.exception("Background pipeline run failed: %s", exc)
            database.update_autonomous_job(job_id, status="failed", error=str(exc))
        finally:
            set_running_job_id(None)

    background_tasks.add_task(_run)
    return {
        "job_id":  job_id,
        "status":  "started",
        "dry_run": dry_run,
        "message": f"Pipeline started {'(dry-run) ' if dry_run else ''}— {req.n_strategies} strategies, "
                   f"min OOS sharpe ≥ {req.min_oos_sharpe}",
    }


async def _execute_pipeline(orchestrator: PipelineOrchestrator, job_id: str) -> None:
    """Execute all pipeline steps for a pre-created job_id."""
    from ..autonomous.orchestrator import _now  # local import avoids re-export confusion

    step_ids: dict[str, str] = {}
    for i, step in enumerate(PIPELINE_STEPS):
        step_ids[step] = database.create_autonomous_job_step(job_id, step, i)

    from ..autonomous.orchestrator import _now as _ts_now
    context: dict = {
        "__dry_run__":   orchestrator.dry_run,
        "__job_id__":    job_id,
        "__started_at__": _ts_now(),
    }
    errors:  list[str] = []
    completed = 0

    for step in PIPELINE_STEPS:
        sid = step_ids[step]
        database.update_autonomous_job(job_id, current_step=step)
        database.update_autonomous_job_step(sid, status="running", started_at=_now())
        logger.info("[job %s] step=%s starting", job_id[:8], step)

        try:
            result = await orchestrator._run_step(step, job_id, context)
            database.update_autonomous_job_step(
                sid, status="completed", completed_at=_now(),
                result=json.dumps(result),
            )
            context[step] = result
            completed += 1
            database.update_autonomous_job(job_id, completed_steps=completed)
        except Exception as exc:
            errors.append(f"{step}: {exc}")
            logger.exception("[job %s] step=%s failed: %s", job_id[:8], step, exc)
            database.update_autonomous_job_step(
                sid, status="failed", completed_at=_now(), error=str(exc)
            )
            if step in ("scanner", "strategy_discovery"):
                context[step] = {}
                continue
            database.update_autonomous_job(
                job_id, status="failed", completed_at=_now(),
                current_step=step, error=str(exc),
            )
            return

    final_status = "completed" if not errors else "partial"
    database.update_autonomous_job(
        job_id, status=final_status, completed_at=_now(),
        current_step=None, completed_steps=completed,
        error="; ".join(errors) if errors else None,
    )


@router.post("/resume")
async def resume_job(req: ResumeRequest, background_tasks: BackgroundTasks):
    """Resume a failed or partial pipeline job from the last non-completed step."""
    status = get_pipeline_status()
    if status.get("is_running"):
        raise HTTPException(409, "A pipeline run is already in progress")

    job = database.get_autonomous_job(req.job_id)
    if not job:
        raise HTTPException(404, f"Job {req.job_id} not found")
    if job["status"] in ("running", "completed"):
        raise HTTPException(400, f"Cannot resume a job with status={job['status']!r}")

    orchestrator = PipelineOrchestrator()
    set_running_job_id(req.job_id)

    async def _resume():
        try:
            await orchestrator.resume_failed_job(req.job_id)
        except Exception as exc:
            logger.exception("Resume failed: %s", exc)
            database.update_autonomous_job(req.job_id, status="failed", error=str(exc))
        finally:
            set_running_job_id(None)

    background_tasks.add_task(_resume)
    return {
        "job_id":  req.job_id,
        "status":  "resuming",
        "message": "Pipeline resume started in background",
    }


@router.get("/jobs")
def list_jobs(limit: int = 20):
    """List recent pipeline jobs."""
    jobs = database.get_autonomous_jobs(limit=limit)
    enriched = []
    for job in jobs:
        steps = database.get_autonomous_job_steps(job["id"])
        enriched.append({**job, "steps": steps})
    return {"jobs": enriched}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    """Full detail for a single pipeline job including all steps."""
    job = database.get_autonomous_job(job_id)
    if not job:
        raise HTTPException(404, f"Job {job_id} not found")
    steps = database.get_autonomous_job_steps(job_id)
    recs  = database.get_autonomous_recommendations(limit=200)
    job_recs = [r for r in recs if r.get("job_id") == job_id]
    return {**job, "steps": steps, "recommendations": job_recs}


@router.get("/report/latest")
def get_latest_report():
    """Return the most recent daily report."""
    report = database.get_latest_autonomous_report()
    if not report:
        return {"message": "No reports generated yet"}
    return report


@router.get("/reports")
def list_reports(limit: int = 10):
    """List recent daily reports."""
    return {"reports": database.get_autonomous_reports(limit=limit)}


@router.get("/reports/{report_id}")
def get_report(report_id: str, format: str = "json"):
    """
    Return a specific daily report.
    ?format=markdown returns a markdown-formatted export.
    """
    report = database.get_autonomous_report(report_id)
    if not report:
        raise HTTPException(404, f"Report {report_id} not found")
    if format == "markdown":
        md = _report_to_markdown(report)
        return {"report_id": report_id, "format": "markdown", "content": md}
    return report


@router.get("/recommendations")
def list_recommendations(status: str | None = None, limit: int = 50):
    """
    List rule-based recommendations.
    Filter by status: pending | approved | rejected | auto_executed
    """
    recs = database.get_autonomous_recommendations(status=status, limit=limit)
    # Enrich with candidate / session snapshots
    enriched = []
    for rec in recs:
        entry = dict(rec)
        if rec.get("candidate_id"):
            c = database.get_strategy_candidate(rec["candidate_id"])
            entry["candidate"] = {
                "id":             c["id"],
                "name":           c["name"],
                "status":         c["status"],
                "sharpe":         c.get("sharpe"),
                "ranking_score":  c.get("ranking_score"),
            } if c else None
        if rec.get("session_id"):
            s = database.get_paper_session(rec["session_id"])
            entry["session"] = {
                "id":           s["id"],
                "status":       s["status"],
                "total_return": s.get("total_return"),
                "sharpe":       s.get("sharpe"),
                "degradation":  s.get("degradation"),
            } if s else None
        enriched.append(entry)
    return {"recommendations": enriched, "total": len(enriched)}


@router.post("/recommendations/{rec_id}/approve")
def approve_recommendation(rec_id: str, req: ReviewRequest):
    """Mark a rule-based recommendation as approved by a human."""
    rec = database.get_autonomous_recommendation(rec_id)
    if not rec:
        raise HTTPException(404, f"Recommendation {rec_id} not found")
    if rec["status"] not in ("pending",):
        raise HTTPException(
            400,
            f"Recommendation is already {rec['status']!r} — can only approve 'pending'",
        )
    database.update_autonomous_recommendation(
        rec_id,
        status="approved",
        reviewed_at=now_syd_iso(),
        reviewed_by=req.reviewed_by,
    )
    return {"id": rec_id, "status": "approved", "reviewed_by": req.reviewed_by}


@router.post("/recommendations/{rec_id}/reject")
def reject_recommendation(rec_id: str, req: ReviewRequest):
    """Mark a rule-based recommendation as rejected by a human."""
    rec = database.get_autonomous_recommendation(rec_id)
    if not rec:
        raise HTTPException(404, f"Recommendation {rec_id} not found")
    if rec["status"] not in ("pending",):
        raise HTTPException(
            400,
            f"Recommendation is already {rec['status']!r} — can only reject 'pending'",
        )
    database.update_autonomous_recommendation(
        rec_id,
        status="rejected",
        reviewed_at=now_syd_iso(),
        reviewed_by=req.reviewed_by,
    )
    return {"id": rec_id, "status": "rejected", "reviewed_by": req.reviewed_by}


# ── Scheduler ─────────────────────────────────────────────────────────────────

@router.get("/schedule")
def get_schedule():
    """Return current scheduler configuration and next_run_at."""
    cfg = database.get_schedule_config()
    scheduler = get_scheduler()
    cfg["next_run_at"] = scheduler.get_next_run_at()
    return cfg


@router.put("/schedule")
def update_schedule(req: ScheduleUpdateRequest):
    """Update scheduler configuration (partial update)."""
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(400, "No fields to update")
    database.update_schedule_config(**updates)
    cfg = database.get_schedule_config()
    scheduler = get_scheduler()
    cfg["next_run_at"] = scheduler.get_next_run_at()
    return cfg


@router.post("/schedule/trigger-now")
async def trigger_now(req: TriggerNowRequest, background_tasks: BackgroundTasks):
    """Immediately trigger a pipeline run via the scheduler (respects overlap guard)."""
    scheduler = get_scheduler()
    try:
        job_id = await scheduler.trigger_now(dry_run=req.dry_run)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return {
        "job_id":  job_id,
        "status":  "started",
        "dry_run": req.dry_run,
        "message": f"Pipeline triggered immediately {'(dry-run)' if req.dry_run else ''}",
    }


@router.post("/schedule/enable")
def enable_schedule():
    """Enable the daily scheduler."""
    database.update_schedule_config(enabled=1)
    return {"enabled": True, "message": "Scheduler enabled"}


@router.post("/schedule/disable")
def disable_schedule():
    """Disable the daily scheduler."""
    database.update_schedule_config(enabled=0)
    return {"enabled": False, "message": "Scheduler disabled"}


# ── Candidate timeline ────────────────────────────────────────────────────────

@router.get("/candidates/{candidate_id}/timeline")
def get_candidate_timeline(candidate_id: str, limit: int = 100):
    """Return lifecycle event history for a candidate."""
    candidate = database.get_strategy_candidate(candidate_id)
    if not candidate:
        raise HTTPException(404, f"Candidate {candidate_id} not found")
    events = database.get_candidate_events(candidate_id, limit=limit)
    return {
        "candidate_id":   candidate_id,
        "candidate_name": candidate.get("name", candidate_id[:8]),
        "current_status": candidate.get("status"),
        "events":         events,
        "total":          len(events),
    }


@router.get("/candidates/{candidate_id}/profitability")
def get_candidate_profitability(candidate_id: str, limit: int = 10):
    """
    Phase 4.9 profitability validation history for a candidate, most recent
    first. `latest` is the single most recent record (or null if the
    strategy hasn't been evaluated yet — e.g. still in internal paper mode).
    """
    candidate = database.get_strategy_candidate(candidate_id)
    if not candidate:
        raise HTTPException(404, f"Candidate {candidate_id} not found")
    history = database.get_profitability_validations(candidate_id, limit=limit)
    return {
        "candidate_id": candidate_id,
        "candidate_name": candidate.get("name", candidate_id[:8]),
        "latest": history[0] if history else None,
        "history": history,
        "total": len(history),
    }


@router.get("/config/thresholds")
def get_default_thresholds():
    """Return current and default promotion thresholds."""
    current = database.get_current_thresholds()
    return {
        "current_thresholds": current or DEFAULT_THRESHOLDS,
        "default_thresholds": DEFAULT_THRESHOLDS,
        "pipeline_steps":     PIPELINE_STEPS,
    }


@router.put("/config/thresholds")
def update_thresholds(req: ThresholdUpdateRequest):
    """Update promotion thresholds and record the change in history."""
    old_thresholds = database.get_current_thresholds() or DEFAULT_THRESHOLDS
    # Only update provided fields
    fields = {k: v for k, v in req.model_dump(exclude={"changed_by", "reason"}).items() if v is not None}
    if not fields:
        raise HTTPException(400, "No threshold fields to update")
    new_thresholds = {**old_thresholds, **fields}
    database.save_current_thresholds(new_thresholds)
    database.save_threshold_history(
        changed_by=req.changed_by,
        old_thresholds=old_thresholds,
        new_thresholds=new_thresholds,
        reason=req.reason,
    )
    return {"thresholds": new_thresholds, "message": "Thresholds updated"}


@router.get("/config/thresholds/history")
def get_threshold_history(limit: int = 20):
    """Return recent threshold change history."""
    return {"history": database.get_threshold_history(limit=limit)}


# ── Dry-run cleanup ───────────────────────────────────────────────────────────

class CleanupDryRunRequest(BaseModel):
    older_than_days: int = 30


@router.post("/cleanup/dry-run-candidates")
def cleanup_dry_run_candidates(req: CleanupDryRunRequest):
    """
    Delete old dry_run=1 strategy candidates that:
    - have no paper trading sessions
    - are not referenced by production recommendations
    - were created more than older_than_days ago

    Never deletes dry_run=0 (production) candidates.
    """
    if req.older_than_days < 1:
        raise HTTPException(400, "older_than_days must be >= 1")
    deleted = database.cleanup_dry_run_candidates(older_than_days=req.older_than_days)
    return {
        "deleted":         deleted,
        "older_than_days": req.older_than_days,
        "message":         f"Deleted {deleted} dry-run candidates older than {req.older_than_days} days",
    }


@router.get("/candidates/scored")
def get_scored_candidates(limit: int = 50, include_dry_run: bool = False):
    """Return top passed candidates with suspicion scores (real-time)."""
    candidates = database.get_strategy_candidates(
        passed_only=True,
        limit=limit,
        exclude_dry_run=not include_dry_run,
    )
    result = []
    for c in candidates:
        score, flags = compute_suspicion_score(c)
        qualifies, reasons = check_promotion_thresholds(c, score, DEFAULT_THRESHOLDS)
        result.append({
            "id":               c["id"],
            "name":             c["name"],
            "status":           c["status"],
            "sharpe":           c.get("sharpe"),
            "oos_sharpe":       (c["oos_metrics"] if isinstance(c.get("oos_metrics"), dict) else (json.loads(c["oos_metrics"]) if c.get("oos_metrics") else {})).get("sharpe"),
            "max_drawdown":     c.get("max_drawdown"),
            "profit_factor":    c.get("profit_factor"),
            "num_trades":       c.get("num_trades"),
            "ranking_score":    c.get("ranking_score"),
            "suspicion_score":  score,
            "suspicion_flags":  flags,
            "qualifies":        qualifies,
            "rejection_reasons": reasons,
        })
    result.sort(key=lambda x: (not x["qualifies"], x["suspicion_score"]))
    return {"candidates": result, "total": len(result)}
