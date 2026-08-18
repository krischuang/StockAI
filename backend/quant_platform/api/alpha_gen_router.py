"""
Alpha Generator API — background job execution, candidate management, alpha library.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import yfinance as yf
import pandas as pd

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from ..core import database
from ..core.timeutils import now_syd_iso
from ..alpha_engine import (
    AlphaGenerator,
    AlphaEvaluator,
    AlphaValidationPipeline,
    PipelineConfig,
)

# Maps AlphaValidationPipeline stage names to the alpha_gen_jobs funnel columns.
# Monte Carlo ruin-probability simulation is the pipeline's overfitting/robustness
# check, so it's surfaced to the dashboard as "overfitting" rather than its
# internal stage name.
_STAGE_COUNT_COLUMN = {
    "structure": "n_structure_passed",
    "signal_quality": "n_signal_passed",
    "backtest": "n_backtest_passed",
    "walk_forward": "n_walkforward_passed",
    "monte_carlo": "n_overfitting_passed",
}

logger = logging.getLogger(__name__)

alpha_gen_router = APIRouter(prefix="/api/alpha-gen", tags=["alpha-gen"])

# ── Universe definitions ───────────────────────────────────────────────────────

_UNIVERSES: dict[str, list[str]] = {
    "faang": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "NFLX"],
    "nasdaq20": [
        "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO",
        "ASML", "AMD", "COST", "NFLX", "ADBE", "QCOM", "TXN", "AMAT",
        "INTU", "MU", "LRCX", "KLAC",
    ],
    "sp_sectors": [
        "XLK", "XLF", "XLV", "XLE", "XLI", "XLC", "XLY", "XLU", "XLP", "XLRE",
    ],
    "etf_mix": [
        "SPY", "QQQ", "IWM", "EFA", "EEM", "GLD", "SLV", "TLT", "HYG", "LQD",
        "XLK", "XLF", "XLV", "XLE", "XLI",
    ],
}


# ── Schemas ────────────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    universe: str = "nasdaq20"
    n_alphas: int = Field(default=20, ge=1, le=200)
    top_n: int = Field(default=10, ge=3, le=30)
    rebalance_freq: str = "W"
    lookback_days: int = Field(default=504, ge=100, le=1260)
    max_depth: int = Field(default=4, ge=2, le=6)
    min_quality: float = Field(default=0.35, ge=0.0, le=1.0)


class StatusUpdate(BaseModel):
    status: str  # accepted | rejected


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_symbols(universe: str) -> list[str]:
    if universe in _UNIVERSES:
        return _UNIVERSES[universe]
    # Allow comma-separated custom list
    return [s.strip().upper() for s in universe.split(",") if s.strip()]


def _download_data(symbols: list[str], lookback_days: int) -> dict[str, pd.DataFrame]:
    period = f"{lookback_days}d"
    raw = yf.download(symbols, period=period, auto_adjust=True, progress=False)
    result: dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        for sym in symbols:
            try:
                df = raw.xs(sym, axis=1, level=1).dropna(how="all")
                if len(df) >= 50:
                    result[sym] = df
            except Exception:
                pass
    else:
        sym = symbols[0]
        df = raw.dropna(how="all")
        if len(df) >= 50:
            result[sym] = df
    return result


def _build_returns_df(raw_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    closes = {sym: df["Close"] for sym, df in raw_data.items() if "Close" in df.columns}
    close_df = pd.DataFrame(closes)
    return close_df.pct_change()


# ── Background job ─────────────────────────────────────────────────────────────

async def _run_generation_job(job_id: str, req: GenerateRequest) -> None:
    started = time.monotonic()
    try:
        symbols = _get_symbols(req.universe)
        logger.info("Alpha gen job %s: fetching %d symbols", job_id, len(symbols))

        raw_data = await asyncio.get_event_loop().run_in_executor(
            None, _download_data, symbols, req.lookback_days
        )
        if len(raw_data) < 5:
            database.update_alpha_job(job_id, status="failed",
                                      error="Insufficient symbols with data")
            return

        evaluator = AlphaEvaluator(raw_data)
        returns_df = _build_returns_df(raw_data)
        generator = AlphaGenerator(max_depth=req.max_depth)
        pipeline = AlphaValidationPipeline(PipelineConfig(max_formula_depth=req.max_depth))

        # Seed generator with existing formula strings to avoid duplicates
        existing = database.get_alpha_formula_strings(req.universe)
        generator._seen.update(existing)

        n_generated = 0
        n_accepted = 0
        stage_counts = {col: 0 for col in _STAGE_COUNT_COLUMN.values()}

        for _ in range(req.n_alphas):
            node = generator.generate_one()
            if node is None:
                continue
            n_generated += 1

            try:
                alpha_df = evaluator.evaluate(node)
            except Exception as exc:
                database.save_alpha_candidate(
                    job_id, node.to_string(), node.complexity(), node.depth(),
                    req.universe, error=str(exc)
                )
                database.update_alpha_job(job_id, n_generated=n_generated, n_accepted=n_accepted, **stage_counts)
                continue

            result = pipeline.run(
                node, alpha_df, returns_df,
                existing_formulas=existing,
                complexity=node.complexity(),
                top_n=req.top_n,
                rebalance_freq=req.rebalance_freq,
            )

            for outcome in result.stage_outcomes:
                col = _STAGE_COUNT_COLUMN.get(outcome.stage)
                if col and outcome.passed:
                    stage_counts[col] += 1

            quality = result.metrics.get("quality_score")
            aid = database.save_alpha_candidate(
                job_id, node.to_string(), node.complexity(), node.depth(),
                req.universe,
                quality_score=quality,
                warnings=result.warnings,
                error=None if result.accepted else "; ".join(result.rejection_reasons),
                stages=result.to_dict()["stages"],
            )

            if result.bt_result is not None:
                bt = result.bt_result
                database.save_alpha_backtest(aid, {
                    "equity_curve": bt.equity_curve,
                    "dates": bt.dates,
                    "metrics": bt.metrics,
                    "is_metrics": bt.is_metrics,
                    "oos_metrics": bt.oos_metrics,
                    "yearly_returns": bt.yearly_returns,
                    "monthly_returns": bt.monthly_returns,
                    "top_holdings": bt.top_holdings,
                    "top_n": req.top_n,
                    "rebalance_freq": req.rebalance_freq,
                })

            if result.accepted and quality is not None and quality >= req.min_quality:
                n_accepted += 1

            database.update_alpha_job(job_id, n_generated=n_generated, n_accepted=n_accepted, **stage_counts)

        database.update_alpha_job(
            job_id,
            status="completed",
            n_generated=n_generated,
            n_accepted=n_accepted,
            completed_at=now_syd_iso(),
            runtime_seconds=round(time.monotonic() - started, 1),
            **stage_counts,
        )
        logger.info("Alpha gen job %s complete: %d generated, %d accepted", job_id, n_generated, n_accepted)

    except Exception as exc:
        logger.exception("Alpha gen job %s crashed", job_id)
        database.update_alpha_job(job_id, status="failed", error=str(exc),
                                  runtime_seconds=round(time.monotonic() - started, 1))


# ── Routes ─────────────────────────────────────────────────────────────────────

@alpha_gen_router.post("/generate")
async def start_generation(req: GenerateRequest, background_tasks: BackgroundTasks) -> dict:
    """Start a background alpha generation job."""
    symbols = _get_symbols(req.universe)
    if len(symbols) < 5:
        raise HTTPException(400, "Universe must have at least 5 symbols")

    params = req.model_dump()
    job_id = database.create_alpha_job(req.universe, req.n_alphas, params)
    background_tasks.add_task(_run_generation_job, job_id, req)
    return {"job_id": job_id, "status": "running", "n_alphas": req.n_alphas}


@alpha_gen_router.get("/jobs/latest")
async def get_latest_job() -> dict:
    """Most recent pipeline run — the Research Pipeline dashboard's primary view."""
    job = database.get_latest_alpha_job()
    if not job:
        raise HTTPException(404, "No pipeline runs yet")
    return job


@alpha_gen_router.get("/jobs")
async def list_jobs(limit: int = 20) -> list[dict]:
    """Pipeline run history."""
    return database.list_alpha_jobs(limit=limit)


@alpha_gen_router.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    job = database.get_alpha_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@alpha_gen_router.get("/candidates")
async def list_candidates(
    universe: str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> list[dict]:
    return database.get_alpha_candidates(universe=universe, status=status, limit=limit)


@alpha_gen_router.get("/candidates/{alpha_id}")
async def get_candidate(alpha_id: str) -> dict:
    candidate = database.get_alpha_candidate(alpha_id)
    if not candidate:
        raise HTTPException(404, "Alpha candidate not found")
    return candidate


@alpha_gen_router.post("/candidates/{alpha_id}/accept")
async def accept_candidate(alpha_id: str) -> dict:
    candidate = database.get_alpha_candidate(alpha_id)
    if not candidate:
        raise HTTPException(404, "Alpha candidate not found")
    database.update_alpha_status(alpha_id, "accepted")
    return {"alpha_id": alpha_id, "status": "accepted"}


@alpha_gen_router.post("/candidates/{alpha_id}/reject")
async def reject_candidate(alpha_id: str) -> dict:
    candidate = database.get_alpha_candidate(alpha_id)
    if not candidate:
        raise HTTPException(404, "Alpha candidate not found")
    database.update_alpha_status(alpha_id, "rejected")
    return {"alpha_id": alpha_id, "status": "rejected"}


@alpha_gen_router.post("/candidates/{alpha_id}/promote")
async def promote_candidate(alpha_id: str) -> dict:
    """Promote alpha to Strategy Registry (creates a strategy entry)."""
    candidate = database.get_alpha_candidate(alpha_id)
    if not candidate:
        raise HTTPException(404, "Alpha candidate not found")

    formula = candidate["formula_str"]
    universe = candidate["universe"]

    # Build a human-readable name from the formula (truncated)
    short = formula if len(formula) <= 48 else formula[:45] + "…"
    name = f"Alpha: {short}"

    # Assemble metrics for the strategy parameters
    params: dict = {
        "formula": formula,
        "universe": universe,
        "complexity": candidate.get("complexity"),
        "depth": candidate.get("depth"),
        "top_n": candidate.get("top_n"),
        "rebalance_freq": candidate.get("rebalance_freq"),
        "source": "alpha_gen",
        "alpha_id": alpha_id,
        "quality_score": candidate.get("quality_score"),
        "sharpe_ratio": candidate.get("sharpe_ratio"),
        "cagr": candidate.get("cagr"),
        "max_drawdown_pct": candidate.get("max_drawdown_pct"),
        "is_sharpe": candidate.get("is_sharpe"),
        "oos_sharpe": candidate.get("oos_sharpe"),
    }

    from ..governance.strategy_governor import StrategyGovernor
    governor = StrategyGovernor({})

    strategy_id = database.upsert_strategy(
        name=name,
        strategy_type="alpha_formula",
        parameters=params,
        status="research",
    )
    governor.register(strategy_id=strategy_id, name=name)

    database.update_alpha_status(alpha_id, "promoted")
    return {"alpha_id": alpha_id, "status": "promoted", "strategy_id": strategy_id}


@alpha_gen_router.get("/library")
async def get_library(universe: str | None = None, limit: int = 100) -> list[dict]:
    """Return all accepted/promoted alphas (the Alpha Library)."""
    accepted = database.get_alpha_candidates(universe=universe, status="accepted", limit=limit)
    promoted = database.get_alpha_candidates(universe=universe, status="promoted", limit=limit)

    seen: set[str] = set()
    library: list[dict] = []
    for c in accepted + promoted:
        if c["id"] not in seen:
            seen.add(c["id"])
            library.append(c)

    library.sort(key=lambda c: c.get("quality_score") or 0, reverse=True)
    return library


@alpha_gen_router.get("/universes")
async def list_universes() -> dict:
    return {k: {"symbols": v, "count": len(v)} for k, v in _UNIVERSES.items()}
