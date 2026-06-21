"""
P5 - Autonomous Quant Research Agent.

Runs a continuous research loop without human intervention:

  Generate Alpha
      ↓
  Backtest
      ↓
  Walk Forward
      ↓
  Monte Carlo
      ↓
  Portfolio Analysis
      ↓
  Rank
      ↓
  Create Report
      ↓
  Register Alpha

WorkerAI integration: each research task is tracked as an autonomous job.
On completion, generates a report and optionally opens a GitHub PR via the
platform's CI integration (configurable).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..core import database
from ..factor_discovery.engine import FactorDiscoveryEngine, DEFAULT_UNIVERSE
from ..regime.detector import RegimeDetector
from ..regime.router import RegimeRouter
from .decay_detector import AlphaDecayDetector
from .reporter import ResearchReporter

logger = logging.getLogger(__name__)


@dataclass
class LoopStatus:
    running: bool = False
    cycle_count: int = 0
    last_cycle_at: str = ""
    last_report_id: str = ""
    last_error: str = ""
    total_generated: int = 0
    total_accepted: int = 0
    total_retired: int = 0


# ── Global state (singleton) ──────────────────────────────────────────────────

_loop_status = LoopStatus()
_loop_task: asyncio.Task | None = None


class AutonomousResearchAgent:
    """
    Self-improving quant researcher.

    Responsibilities
    ────────────────
      Discover  : Generate new factors, alpha combinations, hypotheses
      Evaluate  : Backtest quality, robustness, stability
      Retire    : Detect alpha decay, deactivate poor performers
      Improve   : Suggest new factors, signals, models
      Report    : Generate automated research reports every cycle
    """

    def __init__(
        self,
        universe: list[str] | None = None,
        alphas_per_cycle: int = 200,
        cycle_interval_hours: float = 24.0,
        auto_retire: bool = False,
        regime_method: str = "rule_based",
    ) -> None:
        self.universe = universe or DEFAULT_UNIVERSE
        self.alphas_per_cycle = alphas_per_cycle
        self.cycle_interval_hours = cycle_interval_hours
        self._discovery = FactorDiscoveryEngine(universe=self.universe)
        self._decay_detector = AlphaDecayDetector(auto_retire=auto_retire)
        self._regime_detector = RegimeDetector(method=regime_method)
        self._regime_router = RegimeRouter()
        self._reporter = ResearchReporter()

    # ── Public API ─────────────────────────────────────────────────────────────

    async def run_single_cycle(self) -> dict:
        """Execute one full research cycle and return the report."""
        logger.info("Autonomous cycle starting — target %d alphas", self.alphas_per_cycle)

        # 1. Detect current market regime
        try:
            regime_state = self._regime_detector.detect()
        except Exception as exc:
            logger.warning("Regime detection failed: %s", exc)
            regime_state = None

        # 2. Run factor discovery + validation
        cycle_job = await self._discovery.run_cycle(n_alphas=self.alphas_per_cycle)

        # 3. Decay detection on existing alphas
        try:
            decay_report = self._decay_detector.run()
        except Exception as exc:
            logger.warning("Decay detection failed: %s", exc)
            decay_report = None

        # 4. Auto-promote top alphas to governance
        self._promote_top_alphas(cycle_job)

        # 5. Generate research report
        try:
            report = self._reporter.generate(cycle_job, decay_report, regime_state)
        except Exception as exc:
            logger.error("Report generation failed: %s", exc)
            report = None

        # Update global status
        _loop_status.cycle_count += 1
        _loop_status.last_cycle_at = datetime.utcnow().isoformat()
        _loop_status.last_report_id = report.report_id if report else ""
        _loop_status.total_generated += cycle_job.n_generated
        _loop_status.total_accepted += cycle_job.n_accepted
        if decay_report:
            _loop_status.total_retired += len(decay_report.retired_ids)

        return report.to_dict() if report else {"status": "completed", "error": "report generation failed"}

    async def start_loop(self) -> None:
        """Start the continuous research loop (runs indefinitely)."""
        global _loop_task
        if _loop_status.running:
            logger.info("Research loop already running")
            return

        _loop_status.running = True
        logger.info("Autonomous research loop started (interval=%.1fh)", self.cycle_interval_hours)

        try:
            while _loop_status.running:
                try:
                    await self.run_single_cycle()
                except Exception as exc:
                    _loop_status.last_error = str(exc)
                    logger.exception("Cycle failed: %s", exc)

                await asyncio.sleep(self.cycle_interval_hours * 3600)
        finally:
            _loop_status.running = False
            logger.info("Autonomous research loop stopped")

    def stop_loop(self) -> None:
        """Signal the loop to stop after the current cycle."""
        _loop_status.running = False
        logger.info("Stop signal sent to research loop")

    @staticmethod
    def get_status() -> dict:
        return {
            "running": _loop_status.running,
            "cycle_count": _loop_status.cycle_count,
            "last_cycle_at": _loop_status.last_cycle_at,
            "last_report_id": _loop_status.last_report_id,
            "last_error": _loop_status.last_error,
            "total_generated": _loop_status.total_generated,
            "total_accepted": _loop_status.total_accepted,
            "total_retired": _loop_status.total_retired,
        }

    # ── Internal ───────────────────────────────────────────────────────────────

    def _promote_top_alphas(self, cycle_job: Any, top_k: int = 5) -> None:
        """Register the top-K alphas from the cycle into the governance pipeline."""
        top = getattr(cycle_job, "top_alphas", [])[:top_k]
        for alpha in top:
            alpha_id = alpha.get("alpha_id", "")
            formula  = alpha.get("formula", "")
            score    = alpha.get("ranking_score", 0.0)
            if not alpha_id or score < 0.35:
                continue
            try:
                database.upsert_strategy(
                    name=f"AutoAlpha_{alpha_id[:8]}",
                    strategy_type="alpha_formula",
                    parameters={
                        "alpha_id": alpha_id,
                        "formula": formula,
                        "ranking_score": score,
                        "source": "autonomous_discovery",
                    },
                    status="research",
                )
                logger.info("Promoted alpha %s (score=%.3f)", alpha_id[:8], score)
            except Exception as exc:
                logger.debug("Failed to promote alpha %s: %s", alpha_id[:8], exc)


# ── Module-level lifecycle functions (for FastAPI lifespan) ───────────────────

def get_loop_status() -> dict:
    return AutonomousResearchAgent.get_status()


async def launch_background_loop(
    universe: list[str] | None = None,
    alphas_per_cycle: int = 100,
    cycle_interval_hours: float = 24.0,
) -> None:
    """Launch as a non-blocking background asyncio task."""
    global _loop_task
    agent = AutonomousResearchAgent(
        universe=universe,
        alphas_per_cycle=alphas_per_cycle,
        cycle_interval_hours=cycle_interval_hours,
    )
    _loop_task = asyncio.create_task(agent.start_loop())
    logger.info("Background research loop task created")
