"""
Phase 4 — Rule-Based Autonomous Quant Pipeline Orchestrator.

Runs the full daily research-to-paper-trading pipeline using deterministic,
rule-based logic only.  No WorkerAI, no AI recommendations, no live trading.

Pipeline steps
──────────────
  1. scanner               — rank universe symbols (soft-fail)
  2. strategy_discovery    — generate + backtest new strategy candidates
  3. candidate_selection   — rank and filter top candidates
  4. suspicion_scoring     — score each candidate for signs of overfitting
  5. paper_session_creation— auto-promote qualified candidates to paper trading
  6. paper_trading_step    — run one forward step for every ACTIVE session
  7. decay_check           — flag degrading paper sessions
  8. report_generation     — persist daily report + recommendations

Promotion thresholds (all configurable)
────────────────────────────────────────
  min_oos_sharpe            ≥ 0.8
  max_drawdown              ≤ 20 %
  min_profit_factor         ≥ 1.3
  max_profit_factor_cap     ≤ 8.0   (higher → suspicious)
  min_trades                ≥ 25
  max_val_oos_degradation   OOS sharpe ≥ 50 % of validation sharpe
  max_suspicion_score       ≤ 40 / 100
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, date
from typing import Any

import numpy as np

from ..core import database
from ..paper_trading.session_runner import run_step
from ..strategy_discovery.definitions import StrategyStatus
from ..strategy_discovery.pipeline import StrategyDiscoveryPipeline

logger = logging.getLogger(__name__)

PIPELINE_STEPS = [
    "scanner",
    "strategy_discovery",
    "candidate_selection",
    "suspicion_scoring",
    "paper_session_creation",
    "paper_trading_step",
    "decay_check",
    "report_generation",
]

DEFAULT_THRESHOLDS: dict = {
    "min_oos_sharpe":           0.8,
    "max_drawdown":             0.20,
    "min_profit_factor":        1.3,
    "max_profit_factor_cap":    8.0,
    "min_trades":               25,
    "max_val_oos_degradation":  0.50,   # OOS must be ≥ 50 % of val sharpe
    "max_suspicion_score":      40.0,
}

DEFAULT_N_STRATEGIES = 20   # strategies to generate per run (kept small for speed)


# ── Singleton run-state ───────────────────────────────────────────────────────

_running_job_id: str | None = None


def _now() -> str:
    return datetime.utcnow().isoformat()


# ── Suspicion scoring ─────────────────────────────────────────────────────────

def compute_suspicion_score(candidate: dict) -> tuple[float, list[str]]:
    """
    Deterministic suspicion scorer.  Returns (score 0-100, list[flag]).
    Higher score → more suspicious → less likely to promote.
    """
    score = 0.0
    flags: list[str] = []

    num_trades    = int(candidate.get("num_trades") or 0)
    profit_factor = float(candidate.get("profit_factor") or 0.0)
    max_dd        = abs(float(candidate.get("max_drawdown") or 0.0))
    recent_3m     = float(candidate.get("recent_3m_return") or 0.0)
    n_stocks      = int(candidate.get("n_stocks_tested") or 0)

    train_m = _parse_json(candidate.get("train_metrics"))
    val_m   = _parse_json(candidate.get("val_metrics"))
    oos_m   = _parse_json(candidate.get("oos_metrics"))

    train_sharpe = float((train_m or {}).get("sharpe") or 0.0)
    val_sharpe   = float((val_m   or {}).get("sharpe") or 0.0)
    oos_sharpe   = float((oos_m   or {}).get("sharpe") or 0.0)
    train_trades = int((train_m or {}).get("num_trades") or 0)
    oos_trades   = int((oos_m   or {}).get("num_trades") or 0)

    # 1. Trade count
    if num_trades < 15:
        score += 30
        flags.append(f"critically_few_trades({num_trades})")
    elif num_trades < 30:
        score += 15
        flags.append(f"few_trades({num_trades})")

    # 2. Extremely high profit factor (curve-fitting red flag)
    if profit_factor > 15:
        score += 45  # must exceed the 40-point suspicion gate by itself
        flags.append(f"extreme_profit_factor({profit_factor:.1f})")
    elif profit_factor > 8:
        score += 20
        flags.append(f"very_high_profit_factor({profit_factor:.1f})")
    elif profit_factor > 5:
        score += 10
        flags.append(f"high_profit_factor({profit_factor:.1f})")

    # 3. Train / val / OOS Sharpe instability
    sharpes = [s for s in [train_sharpe, val_sharpe, oos_sharpe] if s != 0.0]
    if len(sharpes) >= 2:
        mean_s = float(np.mean(sharpes))
        if abs(mean_s) > 0.05:
            cv = float(np.std(sharpes)) / abs(mean_s)
            if cv > 1.2:
                score += 20
                flags.append(f"high_period_instability(cv={cv:.2f})")
            elif cv > 0.7:
                score += 10
                flags.append(f"moderate_period_instability(cv={cv:.2f})")

    # 4. OOS underperformance vs train
    if train_sharpe > 0.3 and oos_sharpe < train_sharpe * 0.40:
        score += 15
        flags.append(
            f"oos_collapse(oos={oos_sharpe:.2f}_vs_train={train_sharpe:.2f})"
        )

    # 5. High drawdown
    if max_dd > 0.35:
        score += 15
        flags.append(f"extreme_drawdown({max_dd*100:.1f}%)")
    elif max_dd > 0.25:
        score += 8
        flags.append(f"high_drawdown({max_dd*100:.1f}%)")

    # 6. Recent 3-month negative performance
    if recent_3m < -0.10:
        score += 15
        flags.append(f"bad_recent_3m({recent_3m*100:.1f}%)")
    elif recent_3m < -0.05:
        score += 8
        flags.append(f"negative_recent_3m({recent_3m*100:.1f}%)")

    # 7. Single-symbol concentration (poor generalization signal)
    if n_stocks <= 1:
        score += 12
        flags.append("single_symbol_only")
    elif n_stocks <= 2:
        score += 5
        flags.append(f"narrow_universe({n_stocks}_stocks)")

    # 8. OOS trade count much lower than train (strategy may not fire in recent data)
    if train_trades > 10 and oos_trades < train_trades * 0.25:
        score += 10
        flags.append(
            f"oos_trade_drought(oos={oos_trades}_vs_train={train_trades})"
        )

    return min(score, 100.0), flags


# ── Promotion threshold check ─────────────────────────────────────────────────

def check_promotion_thresholds(
    candidate: dict,
    suspicion_score: float,
    thresholds: dict,
) -> tuple[bool, list[str]]:
    """
    Returns (qualifies, rejection_reasons).
    Qualifies=True only when all thresholds pass.
    """
    reasons: list[str] = []

    oos_m      = _parse_json(candidate.get("oos_metrics")) or {}
    val_m      = _parse_json(candidate.get("val_metrics")) or {}
    oos_sharpe = float(oos_m.get("sharpe") or 0.0)
    val_sharpe = float(val_m.get("sharpe") or 0.0)
    max_dd     = abs(float(candidate.get("max_drawdown") or 0.0))
    pf         = float(candidate.get("profit_factor") or 0.0)
    n_trades   = int(candidate.get("num_trades") or 0)

    if oos_sharpe < thresholds["min_oos_sharpe"]:
        reasons.append(
            f"oos_sharpe {oos_sharpe:.2f} < min {thresholds['min_oos_sharpe']}"
        )
    if max_dd > thresholds["max_drawdown"]:
        reasons.append(
            f"drawdown {max_dd*100:.1f}% > max {thresholds['max_drawdown']*100:.0f}%"
        )
    if pf < thresholds["min_profit_factor"]:
        reasons.append(
            f"profit_factor {pf:.2f} < min {thresholds['min_profit_factor']}"
        )
    if pf > thresholds["max_profit_factor_cap"]:
        reasons.append(
            f"profit_factor {pf:.2f} > cap {thresholds['max_profit_factor_cap']} (suspicious)"
        )
    if n_trades < thresholds["min_trades"]:
        reasons.append(
            f"num_trades {n_trades} < min {thresholds['min_trades']}"
        )
    # Validation-to-OOS degradation gate
    max_deg = thresholds["max_val_oos_degradation"]
    if val_sharpe > 0.1 and oos_sharpe < val_sharpe * (1.0 - max_deg):
        reasons.append(
            f"val→oos degradation "
            f"({(1.0 - oos_sharpe / val_sharpe) * 100:.0f}% > max {max_deg*100:.0f}%)"
        )
    if suspicion_score > thresholds["max_suspicion_score"]:
        reasons.append(
            f"suspicion_score {suspicion_score:.0f} > max "
            f"{thresholds['max_suspicion_score']:.0f}"
        )

    return (len(reasons) == 0), reasons


# ── Paper-session decay check (rule-based) ────────────────────────────────────

def check_session_degradation(session: dict) -> str:
    """Returns 'OK', 'WATCH', or 'DEGRADED'."""
    total_return = float(session.get("total_return") or 0.0)
    max_dd       = abs(float(session.get("max_drawdown") or 0.0))
    sharpe       = float(session.get("sharpe") or 0.0)
    win_rate     = float(session.get("win_rate") or 0.0)
    n_trades     = int(session.get("total_trades") or 0)

    if (
        max_dd > 0.15
        or sharpe < -0.5
        or total_return < -0.15
        or (n_trades >= 10 and win_rate < 0.30)
    ):
        return "DEGRADED"
    if (
        max_dd > 0.08
        or sharpe < 0.0
        or total_return < -0.06
        or (n_trades >= 5 and win_rate < 0.40)
    ):
        return "WATCH"
    return "OK"


# ── Orchestrator ──────────────────────────────────────────────────────────────

class PipelineOrchestrator:
    """
    Step-based, recoverable daily pipeline orchestrator.

    run_once()           — run the full 8-step pipeline once
    resume_failed_job()  — restart a job from its first non-completed step
    get_status()         — return latest job summary
    get_latest_report()  — return latest daily report
    """

    def __init__(
        self,
        thresholds:          dict | None = None,
        n_strategies:        int         = DEFAULT_N_STRATEGIES,
        dry_run:             bool        = False,
        max_runtime_minutes: int         = 120,
    ) -> None:
        self.thresholds          = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.n_strategies        = n_strategies
        self.dry_run             = dry_run
        self.max_runtime_minutes = max_runtime_minutes

    # ── Public API ─────────────────────────────────────────────────────────────

    async def run_once(self, job_id: str | None = None, dry_run: bool | None = None) -> str:
        """
        Execute the full pipeline.  Returns the job_id.
        If job_id is provided (pre-created by the router), it is used directly.
        dry_run overrides self.dry_run if provided.
        """
        global _running_job_id

        effective_dry_run = self.dry_run if dry_run is None else dry_run
        started_at = _now()

        if job_id is None:
            job_id = database.create_autonomous_job(
                config=json.dumps({
                    "thresholds":   self.thresholds,
                    "n_strategies": self.n_strategies,
                    "dry_run":      effective_dry_run,
                })
            )

        _running_job_id = job_id
        database.update_autonomous_job(
            job_id, status="running", dry_run=int(effective_dry_run)
        )

        step_ids: dict[str, str] = {}
        for i, step in enumerate(PIPELINE_STEPS):
            step_ids[step] = database.create_autonomous_job_step(job_id, step, i)

        context: dict[str, Any] = {"__dry_run__": effective_dry_run}
        context["__job_id__"] = job_id
        context["__started_at__"] = started_at
        errors:  list[str]      = []
        completed = 0

        for step in PIPELINE_STEPS:
            # Timeout check
            if self._is_timed_out(started_at):
                database.update_autonomous_job(
                    job_id,
                    status="timeout",
                    completed_at=_now(),
                    current_step=step,
                    error=f"Exceeded max_runtime_minutes={self.max_runtime_minutes}",
                )
                _running_job_id = None
                return job_id

            sid = step_ids[step]
            database.update_autonomous_job(job_id, current_step=step)
            database.update_autonomous_job_step(sid, status="running", started_at=_now())
            database.touch_job_heartbeat(job_id)
            logger.info("[job %s] step=%s starting dry_run=%s", job_id[:8], step, effective_dry_run)

            try:
                result = await self._run_step(step, job_id, context)
                database.update_autonomous_job_step(
                    sid,
                    status="completed",
                    completed_at=_now(),
                    result=json.dumps(result),
                )
                context[step] = result
                completed += 1
                database.update_autonomous_job(job_id, completed_steps=completed)
                logger.info("[job %s] step=%s completed", job_id[:8], step)

            except Exception as exc:
                err_msg = f"{step}: {exc}"
                errors.append(err_msg)
                logger.exception("[job %s] step=%s failed: %s", job_id[:8], step, exc)
                database.update_autonomous_job_step(
                    sid,
                    status="failed",
                    completed_at=_now(),
                    error=str(exc),
                )
                if step in ("scanner", "strategy_discovery"):
                    context[step] = {}
                    continue
                database.update_autonomous_job(
                    job_id,
                    status="failed",
                    completed_at=_now(),
                    current_step=step,
                    error=str(exc),
                )
                _running_job_id = None
                return job_id

        final_status = "completed" if not errors else "partial"
        database.update_autonomous_job(
            job_id,
            status=final_status,
            completed_at=_now(),
            current_step=None,
            completed_steps=completed,
            error="; ".join(errors) if errors else None,
        )
        _running_job_id = None
        logger.info("[job %s] finished status=%s dry_run=%s", job_id[:8], final_status, effective_dry_run)
        return job_id

    def _is_timed_out(self, started_at: str) -> bool:
        if not self.max_runtime_minutes:
            return False
        try:
            start_dt = datetime.fromisoformat(started_at)
            elapsed = (datetime.utcnow() - start_dt).total_seconds() / 60
            return elapsed > self.max_runtime_minutes
        except Exception:
            return False

    async def resume_failed_job(self, job_id: str) -> str:
        """Resume a failed/partial job from its first non-completed step."""
        global _running_job_id

        job = database.get_autonomous_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        if job["status"] == "running":
            raise ValueError("Job is already running")
        if job["status"] == "completed":
            raise ValueError("Job already completed successfully")

        steps = {s["step_name"]: s for s in database.get_autonomous_job_steps(job_id)}
        config = _parse_json(job.get("config")) or {}
        thresholds   = config.get("thresholds", self.thresholds)
        n_strategies = config.get("n_strategies", self.n_strategies)

        # Restore thresholds from job config
        self.thresholds   = thresholds
        self.n_strategies = n_strategies

        _running_job_id = job_id
        database.update_autonomous_job(job_id, status="running", error=None)

        # Restore dry_run flag from original job config
        dry_run_flag = bool(config.get("dry_run", False)) or bool(int(job.get("dry_run") or 0))
        context: dict[str, Any] = {
            "__dry_run__": dry_run_flag,
            "__job_id__":  job_id,
            "__started_at__": job.get("started_at") or _now(),
        }
        errors:  list[str]      = []
        completed = int(job.get("completed_steps") or 0)

        for step in PIPELINE_STEPS:
            step_rec = steps.get(step)
            if step_rec and step_rec["status"] == "completed":
                context[step] = _parse_json(step_rec.get("result")) or {}
                continue

            sid = step_rec["id"] if step_rec else database.create_autonomous_job_step(
                job_id, step, PIPELINE_STEPS.index(step)
            )
            database.update_autonomous_job(job_id, current_step=step)
            database.update_autonomous_job_step(
                sid, status="running", started_at=_now(), error=None
            )
            database.touch_job_heartbeat(job_id)
            logger.info("[resume %s] step=%s starting", job_id[:8], step)

            try:
                result = await self._run_step(step, job_id, context)
                database.update_autonomous_job_step(
                    sid,
                    status="completed",
                    completed_at=_now(),
                    result=json.dumps(result),
                )
                context[step] = result
                completed += 1
                database.update_autonomous_job(job_id, completed_steps=completed)

            except Exception as exc:
                err_msg = f"{step}: {exc}"
                errors.append(err_msg)
                logger.exception("[resume %s] step=%s failed: %s", job_id[:8], step, exc)
                database.update_autonomous_job_step(
                    sid, status="failed", completed_at=_now(), error=str(exc)
                )
                context[step] = {}
                if step not in ("scanner", "strategy_discovery"):
                    database.update_autonomous_job(
                        job_id,
                        status="failed",
                        completed_at=_now(),
                        current_step=step,
                        error=str(exc),
                    )
                    _running_job_id = None
                    return job_id

        final_status = "completed" if not errors else "partial"
        database.update_autonomous_job(
            job_id,
            status=final_status,
            completed_at=_now(),
            current_step=None,
            completed_steps=completed,
            error="; ".join(errors) if errors else None,
        )
        _running_job_id = None
        return job_id

    def get_status(self) -> dict:
        jobs = database.get_autonomous_jobs(limit=1)
        latest = jobs[0] if jobs else None
        return {
            "is_running":       _running_job_id is not None,
            "running_job_id":   _running_job_id,
            "latest_job":       latest,
            "latest_report":    database.get_latest_autonomous_report(),
        }

    def get_latest_report(self) -> dict | None:
        return database.get_latest_autonomous_report()

    # ── Step dispatch ──────────────────────────────────────────────────────────

    async def _run_step(
        self,
        step:    str,
        job_id:  str,
        context: dict,
    ) -> dict:
        if step == "scanner":
            return await asyncio.to_thread(self._step_scanner)
        if step == "strategy_discovery":
            return await self._step_strategy_discovery(job_id, context)
        if step == "candidate_selection":
            return await asyncio.to_thread(self._step_candidate_selection, context)
        if step == "suspicion_scoring":
            return await asyncio.to_thread(self._step_suspicion_scoring, context)
        if step == "paper_session_creation":
            return await asyncio.to_thread(
                self._step_paper_session_creation, job_id, context
            )
        if step == "paper_trading_step":
            return await self._step_paper_trading(job_id, context)
        if step == "decay_check":
            return await asyncio.to_thread(self._step_decay_check, job_id, context)
        if step == "report_generation":
            return await asyncio.to_thread(
                self._step_report_generation, job_id, context
            )
        raise ValueError(f"Unknown step: {step}")

    # ── Step 1: Scanner ───────────────────────────────────────────────────────

    def _step_scanner(self) -> dict:
        try:
            from ..scanner.daily_scanner import DailyScanner
            scanner   = DailyScanner(persist=True)
            results   = scanner.scan(universe_name="nasdaq100", top_n=20)
            symbols   = [r.symbol for r in results]
            top_scores = [{"symbol": r.symbol, "score": r.score} for r in results[:10]]
            logger.info("Scanner: %d symbols ranked, top=%s", len(results), symbols[:5])
            return {"symbols_found": len(results), "top_symbols": top_scores}
        except ImportError:
            logger.warning("Scanner skipped: live_trader module not available")
            return {"symbols_found": 0, "top_symbols": [], "skipped": True}

    # ── Step 2: Strategy Discovery ────────────────────────────────────────────

    async def _step_strategy_discovery(self, job_id: str, context: dict | None = None) -> dict:
        run_id   = str(uuid.uuid4())
        dry_run  = (context or {}).get("__dry_run__", False)
        pipeline = StrategyDiscoveryPipeline(
            filter_config=None,
            ranking_weights=None,
        )
        database.create_sd_run(run_id=run_id, config=json.dumps({
            "source": "autonomous_os",
            "job_id": job_id,
            "dry_run": dry_run,
        }))
        await pipeline.run(
            run_id=run_id,
            n_strategies=self.n_strategies,
            universes=None,
            templates=None,
        )
        # Mark candidates as dry_run=1 so they are excluded from production flows
        marked = 0
        if dry_run:
            marked = database.mark_sd_run_candidates_dry_run(run_id, job_id)
            logger.info(
                "[job %s] dry_run: marked %d candidates as dry_run=1 (run=%s)",
                job_id[:8], marked, run_id[:8],
            )
        run_info = database.get_sd_runs(limit=100)
        this_run = next((r for r in run_info if r["id"] == run_id), {})
        return {
            "sd_run_id":   run_id,
            "n_generated": this_run.get("n_generated", 0),
            "n_passed":    this_run.get("n_passed", 0),
            "dry_run":     dry_run,
            "dry_run_candidates_marked": marked if dry_run else 0,
        }

    # ── Step 3: Candidate Selection ───────────────────────────────────────────

    def _step_candidate_selection(self, context: dict) -> dict:
        sd_ctx    = context.get("strategy_discovery", {})
        sd_run_id = sd_ctx.get("sd_run_id")
        dry_run   = context.get("__dry_run__", False)
        # In dry_run mode: include this run's dry_run=1 candidates so we can
        # simulate what would be scored/promoted (no actual promotion happens).
        # In live mode: exclude all dry_run=1 candidates (default behaviour).
        candidates = database.get_strategy_candidates(
            run_id=sd_run_id,
            passed_only=True,
            limit=50,
            exclude_dry_run=not dry_run,
        )
        # Sort by ranking_score descending
        candidates.sort(key=lambda c: float(c.get("ranking_score") or 0.0), reverse=True)
        top = candidates[:20]
        logger.info("Candidate selection: %d passed, selected top %d", len(candidates), len(top))
        return {
            "total_passed":  len(candidates),
            "selected_count": len(top),
            "candidate_ids":  [c["id"] for c in top],
        }

    # ── Step 4: Suspicion Scoring ─────────────────────────────────────────────

    def _step_suspicion_scoring(self, context: dict) -> dict:
        ids       = context.get("candidate_selection", {}).get("candidate_ids", [])
        scored:   list[dict] = []
        for cid in ids:
            candidate = database.get_strategy_candidate(cid)
            if not candidate:
                continue
            score, flags = compute_suspicion_score(candidate)
            scored.append({
                "id":    cid,
                "name":  candidate.get("name", ""),
                "score": score,
                "flags": flags,
            })
            logger.debug(
                "Suspicion score for %s (%s): %.0f flags=%s",
                candidate.get("name", ""), cid[:8], score, flags
            )
        scored.sort(key=lambda s: s["score"])
        logger.info("Suspicion scoring: %d candidates scored", len(scored))

        dry_run = context.get("__dry_run__", False)
        job_id_ctx = context.get("__job_id__", "")
        for scored_item in scored:
            database.save_candidate_event({
                "candidate_id": scored_item["id"],
                "event_type":   "SCORED",
                "reason":       f"suspicion_score={scored_item['score']:.0f} flags={scored_item['flags']}",
                "metadata":     {"score": scored_item["score"], "flags": scored_item["flags"]},
                "job_id":       job_id_ctx,
                "dry_run":      dry_run,
            })

        return {"scores": scored}

    # ── Step 5: Paper Session Creation ────────────────────────────────────────

    def _step_paper_session_creation(self, job_id: str, context: dict) -> dict:
        dry_run    = context.get("__dry_run__", False)
        scores     = context.get("suspicion_scoring", {}).get("scores", [])
        scores_map = {s["id"]: s for s in scores}
        promoted     = 0
        skipped      = 0
        would_promote: list[dict] = []
        would_reject:  list[dict] = []
        would_review:  list[dict] = []

        for cid, score_info in scores_map.items():
            candidate = database.get_strategy_candidate(cid)
            if not candidate:
                continue

            # Hard guard: never promote a dry_run candidate into production
            if candidate.get("dry_run") and not dry_run:
                skipped += 1
                continue

            # Idempotency: check ALL sessions (any status), not just ACTIVE
            existing_sessions = database.get_paper_sessions_for_candidate(cid)
            if existing_sessions:
                skipped += 1
                continue

            # Idempotency: skip if already in paper/live status
            status = candidate.get("status", "")
            if status in (
                StrategyStatus.PAPER_TRADING.value,
                StrategyStatus.LIVE_READY.value,
            ):
                skipped += 1
                continue

            # PASSED_WITH_WARNINGS candidates require human review — never auto-promote
            if candidate.get("candidate_classification") == "PASSED_WITH_WARNINGS":
                candidate_name = candidate.get("name", cid[:8])
                warning_reasons = candidate.get("filter_warnings") or []
                if isinstance(warning_reasons, str):
                    import json as _json
                    try:
                        warning_reasons = _json.loads(warning_reasons)
                    except Exception:
                        warning_reasons = []
                would_review.append({
                    "id":             cid,
                    "name":           candidate_name,
                    "warning_reasons": warning_reasons,
                    "reason":         "PASSED_WITH_WARNINGS — requires human review before promotion",
                })
                database.save_candidate_event({
                    "candidate_id": cid,
                    "event_type":   "REVIEW_REQUIRED",
                    "reason":       "PASSED_WITH_WARNINGS: auto-promotion blocked; human review required",
                    "metadata":     {"warning_reasons": warning_reasons},
                    "job_id":       job_id,
                    "dry_run":      dry_run,
                })
                skipped += 1
                continue

            suspicion = score_info["score"]
            qualifies, rejection_reasons = check_promotion_thresholds(
                candidate, suspicion, self.thresholds
            )

            oos_sharpe = float(
                (_parse_json(candidate.get("oos_metrics")) or {}).get("sharpe") or 0.0
            )
            candidate_name = candidate.get("name", cid[:8])

            if qualifies:
                would_promote.append({"id": cid, "name": candidate_name, "suspicion": suspicion})
                if not dry_run:
                    try:
                        # Idempotency: check recommendation before creating
                        if not database.recommendation_exists(job_id, cid, "promote_to_paper"):
                            database.set_strategy_candidate_status(
                                cid, StrategyStatus.PAPER_TRADING_CANDIDATE.value
                            )
                            session = database.create_paper_session(
                                strategy_candidate_id=cid,
                                initial_cash=100_000.0,
                                notes=f"Auto-promoted by autonomous pipeline (job {job_id[:8]})",
                                config=json.dumps({
                                    "fee_rate":             0.0005,
                                    "slippage_rate":        0.001,
                                    "max_open_positions":   10,
                                    "max_position_pct":     0.10,
                                    "min_cash_buffer_pct":  0.05,
                                    "allow_fractional_shares": True,
                                }),
                            )
                            database.update_paper_session(session["id"], {"status": "ACTIVE"})
                            database.set_strategy_candidate_status(
                                cid, StrategyStatus.PAPER_TRADING.value
                            )
                            database.save_autonomous_recommendation({
                                "job_id":              job_id,
                                "recommendation_type": "promote_to_paper",
                                "candidate_id":        cid,
                                "session_id":          session["id"],
                                "title":               f"Auto-promoted: {candidate_name}",
                                "reason":              (
                                    f"OOS sharpe={oos_sharpe:.2f}, "
                                    f"suspicion_score={suspicion:.0f}/100"
                                ),
                                "data": {
                                    "session_id":      session["id"],
                                    "suspicion_score": suspicion,
                                    "suspicion_flags": score_info["flags"],
                                },
                                "status":          "auto_executed",
                                "suspicion_score": suspicion,
                                "auto_executed":   True,
                                "dry_run":         False,
                            })
                            database.save_candidate_event({
                                "candidate_id": cid,
                                "event_type":   "PROMOTED_TO_PAPER",
                                "from_status":  StrategyStatus.PAPER_TRADING_CANDIDATE.value,
                                "to_status":    StrategyStatus.PAPER_TRADING.value,
                                "reason":       f"Auto-promoted: suspicion={suspicion:.0f}/100",
                                "metadata": {
                                    "session_id":        session["id"],
                                    "oos_sharpe":        oos_sharpe,
                                    "suspicion_score":   suspicion,
                                    "suspicion_flags":   score_info["flags"],
                                },
                                "job_id":  job_id,
                                "dry_run": False,
                            })
                            promoted += 1
                            logger.info(
                                "Auto-promoted %s → session %s (suspicion=%.0f)",
                                candidate_name, session["id"][:8], suspicion
                            )
                    except Exception as exc:
                        logger.warning("Failed to promote %s: %s", cid[:8], exc)
                else:
                    # Dry run — record what WOULD happen
                    if not database.recommendation_exists(job_id, cid, "promote_to_paper"):
                        database.save_autonomous_recommendation({
                            "job_id":              job_id,
                            "recommendation_type": "promote_to_paper",
                            "candidate_id":        cid,
                            "title":               f"[DRY RUN] Would promote: {candidate_name}",
                            "reason":              (
                                f"OOS sharpe={oos_sharpe:.2f}, "
                                f"suspicion_score={suspicion:.0f}/100"
                            ),
                            "data": {
                                "suspicion_score": suspicion,
                                "suspicion_flags": score_info["flags"],
                                "dry_run":         True,
                            },
                            "status":          "dry_run_pending",
                            "suspicion_score": suspicion,
                            "dry_run":         True,
                        })
                        database.save_candidate_event({
                            "candidate_id": cid,
                            "event_type":   "DRY_RUN_WOULD_PROMOTE",
                            "reason":       f"Dry run: would promote with suspicion={suspicion:.0f}/100",
                            "metadata":     {"suspicion_score": suspicion, "oos_sharpe": oos_sharpe},
                            "job_id":       job_id,
                            "dry_run":      True,
                        })
                    promoted += 1
            else:
                would_reject.append({
                    "id": cid, "name": candidate_name,
                    "reasons": rejection_reasons, "suspicion": suspicion
                })
                if not database.recommendation_exists(job_id, cid, "review_candidate"):
                    database.save_autonomous_recommendation({
                        "job_id":              job_id,
                        "recommendation_type": "review_candidate",
                        "candidate_id":        cid,
                        "title":               f"Review rejected: {candidate_name}",
                        "reason":              "; ".join(rejection_reasons),
                        "data": {
                            "rejection_reasons": rejection_reasons,
                            "suspicion_score":   suspicion,
                            "suspicion_flags":   score_info["flags"],
                            "dry_run":           dry_run,
                        },
                        "status":          "pending",
                        "suspicion_score": suspicion,
                        "dry_run":         dry_run,
                    })
                    database.save_candidate_event({
                        "candidate_id": cid,
                        "event_type":   "REJECTED_BY_RULES",
                        "reason":       "; ".join(rejection_reasons[:3]),
                        "metadata":     {
                            "rejection_reasons": rejection_reasons,
                            "suspicion_score":   suspicion,
                        },
                        "job_id":  job_id,
                        "dry_run": dry_run,
                    })
                skipped += 1

        logger.info(
            "Paper session creation: promoted=%d skipped=%d dry_run=%s",
            promoted, skipped, dry_run
        )
        return {
            "promoted":      promoted,
            "skipped":       skipped,
            "would_promote": would_promote if dry_run else [],
            "would_reject":  would_reject  if dry_run else [],
            "would_review":  would_review,
            "dry_run":       dry_run,
        }

    # ── Step 6: Paper Trading Step ────────────────────────────────────────────

    async def _step_paper_trading(self, job_id: str, context: dict) -> dict:
        dry_run = context.get("__dry_run__", False)
        active_sessions = database.get_paper_sessions(status="ACTIVE")

        if dry_run:
            return {
                "sessions_found":   len(active_sessions),
                "sessions_updated": 0,
                "errors":           [],
                "dry_run":          True,
                "skipped_reason":   "dry_run mode — no paper trading steps executed",
            }

        updated = 0
        errors: list[str] = []
        for sess in active_sessions:
            try:
                await asyncio.to_thread(run_step, sess["id"])
                updated += 1
            except Exception as exc:
                err = f"session {sess['id'][:8]}: {exc}"
                errors.append(err)
                logger.warning("[paper_trading_step] %s", err)

        logger.info(
            "Paper trading step: %d/%d sessions updated, %d errors",
            updated, len(active_sessions), len(errors)
        )
        return {
            "sessions_found":   len(active_sessions),
            "sessions_updated": updated,
            "errors":           errors,
        }

    # ── Step 7: Decay Check ───────────────────────────────────────────────────

    def _step_decay_check(self, job_id: str, context: dict) -> dict:
        dry_run   = context.get("__dry_run__", False)
        sessions  = database.get_paper_sessions()
        degraded_ids: list[str] = []
        watch_ids:    list[str] = []

        for sess in sessions:
            if sess["status"] not in ("ACTIVE", "PAUSED"):
                continue
            new_degradation = check_session_degradation(sess)
            old_degradation = sess.get("degradation", "OK")

            if new_degradation != old_degradation:
                if not dry_run:
                    database.update_paper_session(
                        sess["id"],
                        {"degradation": new_degradation, "updated_at": _now()},
                    )

                candidate_id = sess.get("strategy_candidate_id")
                rec_type = "flag_decay" if new_degradation == "DEGRADED" else "flag_watch"
                if not dry_run and not database.recommendation_exists(job_id, candidate_id, rec_type):
                    database.save_autonomous_recommendation({
                        "job_id":              job_id,
                        "recommendation_type": rec_type,
                        "session_id":          sess["id"],
                        "candidate_id":        candidate_id,
                        "title":               f"Session {new_degradation}: {sess['id'][:8]}",
                        "reason":              (
                            f"total_return={sess.get('total_return',0)*100:.1f}%, "
                            f"max_dd={abs(sess.get('max_drawdown',0))*100:.1f}%, "
                            f"sharpe={sess.get('sharpe',0):.2f}"
                        ),
                        "data": {
                            "degradation":       new_degradation,
                            "prev_degradation":  old_degradation,
                            "total_return":      sess.get("total_return"),
                            "max_drawdown":      sess.get("max_drawdown"),
                            "sharpe":            sess.get("sharpe"),
                        },
                        "status":  "pending",
                        "dry_run": False,
                    })
                # Emit lifecycle event
                if candidate_id:
                    event_type = "PAPER_DEGRADED" if new_degradation == "DEGRADED" else "PAPER_WATCH"
                    database.save_candidate_event({
                        "candidate_id": candidate_id,
                        "event_type":   event_type,
                        "from_status":  old_degradation,
                        "to_status":    new_degradation,
                        "reason":       f"Degradation changed to {new_degradation}",
                        "metadata": {
                            "session_id":   sess["id"],
                            "total_return": sess.get("total_return"),
                            "max_drawdown": sess.get("max_drawdown"),
                            "sharpe":       sess.get("sharpe"),
                        },
                        "job_id":  job_id,
                        "dry_run": dry_run,
                    })

            if new_degradation == "DEGRADED":
                degraded_ids.append(sess["id"])
            elif new_degradation == "WATCH":
                watch_ids.append(sess["id"])

        logger.info(
            "Decay check: %d degraded, %d watch, dry_run=%s",
            len(degraded_ids), len(watch_ids), dry_run
        )
        return {
            "degraded_count": len(degraded_ids),
            "watch_count":    len(watch_ids),
            "degraded_ids":   degraded_ids,
            "dry_run":        dry_run,
        }

    # ── Step 8: Report Generation ─────────────────────────────────────────────

    def _step_report_generation(self, job_id: str, context: dict) -> dict:
        scanner_ctx  = context.get("scanner", {})
        sd_ctx       = context.get("strategy_discovery", {})
        sel_ctx      = context.get("candidate_selection", {})
        promo_ctx    = context.get("paper_session_creation", {})
        pt_ctx       = context.get("paper_trading_step", {})
        decay_ctx    = context.get("decay_check", {})

        # Gather recent recs for this job
        all_recs = database.get_autonomous_recommendations(limit=500)
        job_recs = [r for r in all_recs if r.get("job_id") == job_id]

        error_log: list[str] = []
        for step in PIPELINE_STEPS:
            steps = database.get_autonomous_job_steps(job_id)
            for s in steps:
                if s["step_name"] == step and s["status"] == "failed":
                    error_log.append(f"{step}: {s.get('error', 'unknown error')}")

        pt_errors = pt_ctx.get("errors", [])
        error_log.extend(pt_errors)

        summary = {
            "pipeline_steps":        len(PIPELINE_STEPS),
            "scanner_symbols":       scanner_ctx.get("symbols_found", 0),
            "sd_run_id":             sd_ctx.get("sd_run_id"),
            "sd_generated":          sd_ctx.get("n_generated", 0),
            "sd_passed":             sd_ctx.get("n_passed", 0),
            "candidates_selected":   sel_ctx.get("selected_count", 0),
            "candidates_promoted":   promo_ctx.get("promoted", 0),
            "candidates_skipped":    promo_ctx.get("skipped", 0),
            "paper_sessions_stepped": pt_ctx.get("sessions_updated", 0),
            "degraded_sessions":     decay_ctx.get("degraded_count", 0),
            "watch_sessions":        decay_ctx.get("watch_count", 0),
            "recommendations_generated": len(job_recs),
            "dry_run":               context.get("__dry_run__", False),
        }

        report_id = database.save_autonomous_report({
            "job_id":                  job_id,
            "report_date":             date.today().isoformat(),
            "candidates_tested":       sel_ctx.get("total_passed", 0),
            "candidates_promoted":     promo_ctx.get("promoted", 0),
            "paper_sessions_updated":  pt_ctx.get("sessions_updated", 0),
            "degraded_strategies":     decay_ctx.get("degraded_count", 0),
            "scanner_symbols_found":   scanner_ctx.get("symbols_found", 0),
            "recommendations_created": len(job_recs),
            "summary":                 summary,
            "error_log":               error_log,
            "dry_run":                 int(context.get("__dry_run__", False)),
            "started_at":              context.get("__started_at__", ""),
            "finished_at":             _now(),
            "runtime_seconds":         (
                (datetime.fromisoformat(_now()) - datetime.fromisoformat(context.get("__started_at__", _now()))).total_seconds()
                if context.get("__started_at__") else 0
            ),
        })

        logger.info("Report generated: %s", report_id[:8])
        return {"report_id": report_id, "summary": summary}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


# ── Module-level convenience ──────────────────────────────────────────────────

_orchestrator = PipelineOrchestrator()


def get_orchestrator() -> PipelineOrchestrator:
    return _orchestrator


def get_pipeline_status() -> dict:
    return _orchestrator.get_status()


def set_running_job_id(job_id: str | None) -> None:
    global _running_job_id
    _running_job_id = job_id
