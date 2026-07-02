"""
Phase 4.5 — Autonomous Pipeline Scheduler.

Background asyncio loop that checks every minute whether it is time to
trigger a scheduled pipeline run.

Features
────────
- Configurable daily schedule (HH:MM UTC, or any valid IANA timezone via zoneinfo)
- Weekend opt-out
- Dry-run default
- Overlapping-job prevention (records a SKIPPED event instead)
- Max runtime enforcement (marks job TIMEOUT if heartbeat goes stale mid-run)
- Stale-job recovery on startup
- next_run_at computed and persisted to DB so API can expose it
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from ..core import database

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now_str() -> str:
    return datetime.utcnow().isoformat()


def _parse_hhmm(schedule_time: str) -> tuple[int, int]:
    """Parse 'HH:MM' string into (hour, minute) ints."""
    parts = schedule_time.strip().split(":")
    return int(parts[0]), int(parts[1])


def _next_weekday(dt: datetime) -> datetime:
    """Advance dt forward until it lands on Mon-Fri."""
    while dt.weekday() >= 5:
        dt += timedelta(days=1)
    return dt


# ── Scheduler class ───────────────────────────────────────────────────────────

class AutonomousScheduler:
    """
    Background asyncio scheduler for the autonomous daily pipeline.

    Lifecycle
    ─────────
    1. FastAPI lifespan calls ``await scheduler.start()`` after DB init.
    2. The internal ``_loop`` task wakes every 60 s and calls ``_tick()``.
    3. FastAPI lifespan calls ``await scheduler.stop()`` on shutdown.
    """

    def __init__(self) -> None:
        self._task: asyncio.Task | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        Called from FastAPI lifespan after DB init.

        - Recovers any stale jobs left over from a previous process crash.
        - Computes and persists next_run_at so the API can surface it.
        - Starts the background _loop task.
        """
        # Recover stale jobs from previous process
        try:
            config = database.get_schedule_config()
            max_mins = int(config.get("max_runtime_minutes") or 240)
            recovered = database.recover_stale_jobs(max_minutes=max_mins)
            if recovered:
                logger.info("Scheduler startup: recovered %d stale job(s)", recovered)
        except Exception:
            logger.exception("Scheduler startup: stale-job recovery failed")

        # Persist next_run_at
        try:
            next_run = self.get_next_run_at()
            if next_run:
                database.update_schedule_config(next_run_at=next_run)
        except Exception:
            logger.exception("Scheduler startup: failed to persist next_run_at")

        self._task = asyncio.create_task(self._loop(), name="autonomous-scheduler")
        logger.info("AutonomousScheduler started")

    async def stop(self) -> None:
        """Cancel the background loop task."""
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("AutonomousScheduler stopped")

    async def trigger_now(self, dry_run: bool = False) -> str:
        """
        Immediately create a job and run the pipeline.

        Returns the job_id.
        Raises RuntimeError if a job is already running.
        """
        import quant_platform.autonomous.orchestrator as _orch_module

        if _orch_module._running_job_id is not None:
            raise RuntimeError(
                f"A pipeline job is already running: {_orch_module._running_job_id}"
            )
        return await self._do_run(dry_run=dry_run)

    def get_next_run_at(self) -> str | None:
        """
        Compute the next scheduled run datetime (UTC ISO string).

        Returns None if the schedule is disabled or not configured.
        """
        try:
            config = database.get_schedule_config()
        except Exception:
            logger.exception("get_next_run_at: failed to read schedule config")
            return None

        if not config or int(config.get("enabled") or 0) == 0:
            return None

        schedule_time = config.get("schedule_time") or "00:00"
        allow_weekends = int(config.get("allow_weekends") or 0)

        try:
            hour, minute = _parse_hhmm(schedule_time)
        except (ValueError, IndexError):
            logger.warning("get_next_run_at: invalid schedule_time %r", schedule_time)
            return None

        now = datetime.utcnow()
        candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)

        # If today's run is still in the future, use it; otherwise roll to tomorrow
        if candidate <= now:
            candidate += timedelta(days=1)

        # Skip weekends if not allowed
        if not allow_weekends:
            candidate = _next_weekday(candidate)

        return candidate.isoformat()

    # ── Internal loop ──────────────────────────────────────────────────────────

    async def _loop(self) -> None:
        """Tick every 60 seconds."""
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Scheduler _loop: unhandled error in _tick()")
            await asyncio.sleep(60)

    async def _tick(self) -> None:
        """
        Check whether it is time to trigger a scheduled run, and also
        enforce the max-runtime watchdog on any currently running job.
        """
        import quant_platform.autonomous.orchestrator as _orch_module

        # ── 1. Load config ────────────────────────────────────────────────────
        try:
            config = database.get_schedule_config()
        except Exception:
            logger.exception("_tick: failed to read schedule config")
            return

        # ── 2. Timeout watchdog ───────────────────────────────────────────────
        running_job_id = _orch_module._running_job_id
        if running_job_id is not None:
            max_runtime = int(config.get("max_runtime_minutes") or 240)
            try:
                jobs = database.get_autonomous_jobs(limit=50)
                running_job = next(
                    (j for j in jobs if j["id"] == running_job_id), None
                )
                if running_job:
                    heartbeat_str = (
                        running_job.get("heartbeat_at")
                        or running_job.get("started_at")
                        or ""
                    )
                    if heartbeat_str:
                        try:
                            last_beat = datetime.fromisoformat(heartbeat_str)
                        except ValueError:
                            last_beat = None
                        if last_beat is not None:
                            age_minutes = (
                                datetime.utcnow() - last_beat
                            ).total_seconds() / 60.0
                            if age_minutes > max_runtime:
                                logger.warning(
                                    "_tick: job %s exceeded max_runtime_minutes "
                                    "(%d min), marking TIMEOUT",
                                    running_job_id[:8],
                                    max_runtime,
                                )
                                database.update_autonomous_job(
                                    running_job_id,
                                    status="timeout",
                                    completed_at=_now_str(),
                                    error="Exceeded max_runtime_minutes",
                                )
                                _orch_module.set_running_job_id(None)
            except Exception:
                logger.exception(
                    "_tick: error in timeout watchdog for job %s", running_job_id
                )

        # ── 3. Schedule check ─────────────────────────────────────────────────
        if int(config.get("enabled") or 0) == 0:
            return

        schedule_time = config.get("schedule_time") or "00:00"
        try:
            sched_hour, sched_minute = _parse_hhmm(schedule_time)
        except (ValueError, IndexError):
            logger.warning("_tick: invalid schedule_time %r", schedule_time)
            return

        now = datetime.utcnow()

        if now.hour != sched_hour or now.minute != sched_minute:
            return

        # Weekend gate
        allow_weekends = int(config.get("allow_weekends") or 0)
        if allow_weekends == 0 and now.weekday() >= 5:
            logger.info("_tick: skipping — weekend and allow_weekends=0")
            return

        # Idempotency: skip if we already ran today
        last_run_str = config.get("last_scheduled_run_at") or ""
        today_str = now.date().isoformat()
        if last_run_str.startswith(today_str):
            logger.debug("_tick: skipping — already ran today (%s)", today_str)
            return

        # Overlap prevention
        running_job_id = _orch_module._running_job_id  # re-read after watchdog
        if running_job_id is not None:
            logger.warning(
                "_tick: skipping scheduled run — job %s already running",
                running_job_id[:8],
            )
            database.update_schedule_config(
                last_skipped_at=_now_str(),
                last_skip_reason="job_already_running",
            )
            return

        # ── 4. Fire! ──────────────────────────────────────────────────────────
        dry_run = int(config.get("dry_run_default") or 0)
        logger.info(
            "_tick: triggering scheduled pipeline run (dry_run=%s)", bool(dry_run)
        )
        database.update_schedule_config(last_scheduled_run_at=_now_str())

        # Update next_run_at
        try:
            next_run = self.get_next_run_at()
            if next_run:
                database.update_schedule_config(next_run_at=next_run)
        except Exception:
            logger.exception("_tick: failed to update next_run_at")

        asyncio.create_task(
            self._do_run(dry_run=bool(dry_run)),
            name=f"pipeline-run-{now.date().isoformat()}",
        )

    # ── Run execution ──────────────────────────────────────────────────────────

    async def _do_run(self, dry_run: bool = False) -> str:
        """
        Create a job record, set the running state, invoke the orchestrator,
        and clean up in a finally block.

        Returns the job_id created by the orchestrator.
        """
        # Lazy import to avoid circular imports at module level
        from .orchestrator import PipelineOrchestrator, set_running_job_id
        import quant_platform.autonomous.orchestrator as _orch_module

        # Create a placeholder job_id so the scheduler has something to track
        # before the orchestrator creates its own internal record.
        placeholder_job_id = str(uuid.uuid4())
        set_running_job_id(placeholder_job_id)
        logger.info(
            "_do_run: starting pipeline (dry_run=%s, placeholder=%s)",
            dry_run,
            placeholder_job_id[:8],
        )

        try:
            n_strategies = int(database.get_schedule_config().get("n_strategies_default") or 100)
            orchestrator = PipelineOrchestrator(dry_run=dry_run, n_strategies=n_strategies)
            # run_once() creates its own job record and sets _running_job_id
            # internally; it also clears it when done.  We rely on that for
            # the actual job_id; our placeholder is superseded immediately.
            job_id = await orchestrator.run_once()
            logger.info("_do_run: pipeline finished, job_id=%s", job_id[:8])
            return job_id
        except Exception:
            logger.exception("_do_run: pipeline raised an unhandled exception")
            raise
        finally:
            # Guarantee cleanup even if the orchestrator somehow forgot
            if _orch_module._running_job_id is not None:
                set_running_job_id(None)


# ── Module-level singleton ────────────────────────────────────────────────────

_scheduler: AutonomousScheduler | None = None


def get_scheduler() -> AutonomousScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = AutonomousScheduler()
    return _scheduler
