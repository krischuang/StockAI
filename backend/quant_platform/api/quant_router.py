"""
Quant Research OS — lifecycle and workflow API.

Strategy lifecycle:  research → backtesting → paper → approved → live → paused / retired

  GET  /api/quant/overview                      Research dashboard stats
  GET  /api/quant/strategies                    All strategies + lifecycle data
  POST /api/quant/strategies                    Create new strategy idea
  GET  /api/quant/strategies/{id}               Single strategy detail
  PATCH /api/quant/strategies/{id}/transition   Lifecycle state change
  DELETE /api/quant/strategies/{id}             Retire strategy

  GET  /api/quant/alpha/rankings                Latest alpha rankings from DB
  POST /api/quant/alpha/run                     Trigger new ranking run (custom weights)

  POST /api/quant/portfolio/construct           Portfolio construction
  GET  /api/quant/portfolio/methods             Available weighting methods
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from ..core.timeutils import now_syd_iso

from ..core import database
from ..governance.strategy_governor import StrategyGovernor, StrategyStatus
from ..portfolio.constructor import PortfolioConstructor
from ..scanner.daily_scanner import DailyScanner

logger = logging.getLogger(__name__)

quant_router = APIRouter(prefix="/api/quant", tags=["quant"])

# ── Singleton governor ────────────────────────────────────────────────────────

_gov: StrategyGovernor | None = None


def _governor() -> StrategyGovernor:
    global _gov
    if _gov is None:
        _gov = StrategyGovernor({})
    return _gov


# ── Pydantic models ───────────────────────────────────────────────────────────

class CreateStrategyRequest(BaseModel):
    name: str
    type: str = "custom"
    description: str = ""
    universe: list[str] = []
    parameters: dict = {}


class TransitionRequest(BaseModel):
    to_status: str
    reason: str = ""
    by: str = "researcher"


class AlphaRunRequest(BaseModel):
    universe: str = "nasdaq100"
    top_n: int = 20
    factor_weights: dict[str, float] | None = None


class ConstructRequest(BaseModel):
    symbols: list[str]
    method: str = "risk_parity"
    lookback_days: int = 252
    target_vol: float = 0.10
    kelly_fraction: float = 0.25
    max_position_pct: float = 0.20
    min_position_pct: float = 0.02
    expected_returns: dict[str, float] | None = None


# ── Internal helpers ──────────────────────────────────────────────────────────

def _parse_json(v: object) -> dict | list:
    if isinstance(v, (dict, list)):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            pass
    return {}


def _enrich_strategy(s: dict, lc: dict | None, last_bt: dict | None) -> dict:
    lc = lc or {}
    metrics: dict = {}
    if last_bt:
        raw = last_bt.get("metrics", {})
        metrics = _parse_json(raw) if isinstance(raw, str) else (raw or {})  # type: ignore[assignment]

    params = _parse_json(s.get("parameters", "{}"))
    if isinstance(params, dict):
        desc = params.get("description", "")
    else:
        desc = ""

    # Alpha-promoted strategies store backtest metrics directly in parameters.
    # Fall back to those when no traditional backtest run exists.
    if not metrics and isinstance(params, dict) and params.get("source") == "alpha_gen":
        raw_cagr = params.get("cagr")        # stored as pct (e.g. 14.5)
        raw_dd   = params.get("max_drawdown_pct")  # stored as pct (e.g. -22.1)
        metrics = {
            "sharpe_ratio":    params.get("sharpe_ratio"),
            # Frontend pct() multiplies by 100, so convert pct → decimal here
            "cagr":             round(raw_cagr / 100, 6) if raw_cagr is not None else None,
            "max_drawdown_pct": round(raw_dd   / 100, 6) if raw_dd   is not None else None,
        }

    return {
        "id": s["id"],
        "name": s["name"],
        "type": s.get("type", "custom"),
        "description": desc,
        "status": lc.get("status", s.get("status", "research")),
        "allocation_pct": lc.get("allocation_pct", 0.0),
        "sharpe": _safe_float(metrics.get("sharpe_ratio")),
        "cagr": _safe_float(metrics.get("cagr")),
        "max_drawdown": _safe_float(metrics.get("max_drawdown_pct")),
        "total_trades": metrics.get("total_trades"),
        "win_rate": metrics.get("win_rate"),
        "created_at": s.get("created_at", ""),
        "updated_at": lc.get("updated_at", s.get("created_at", "")),
        "live_start_date": lc.get("live_start_date"),
        "paper_start_date": lc.get("paper_start_date"),
        "paused_reason": lc.get("paused_reason"),
        "max_drawdown_pct_limit": lc.get("max_drawdown_pct", 0.15),
        "min_sharpe_limit": lc.get("min_sharpe", 0.50),
    }


def _safe_float(v: object) -> float | None:
    try:
        import math
        f = float(v)  # type: ignore[arg-type]
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


# ── Overview ──────────────────────────────────────────────────────────────────

@quant_router.get("/overview")
def get_overview():
    lifecycles = database.get_all_lifecycles()
    strategies = {s["id"]: s for s in database.get_strategies()}

    # Pipeline counts
    pipeline: dict[str, int] = {
        s: 0 for s in
        ["research", "backtesting", "paper", "approved", "live", "paused", "retired"]
    }
    for lc in lifecycles:
        st = lc.get("status", "research")
        pipeline[st] = pipeline.get(st, 0) + 1

    # Recent transitions
    try:
        recent = database.get_recent_transitions(limit=10)
    except Exception:
        recent = []

    # Live strategy metrics
    live_strategies = []
    live_lcs = [lc for lc in lifecycles if lc.get("status") == "live"]
    for lc in live_lcs:
        sid = lc["strategy_id"]
        strat = strategies.get(sid, {})
        pnl_rows = database.get_strategy_pnl(sid, days=30)
        pnl_rows.sort(key=lambda r: r["date"])

        sharpe_30d: float | None = None
        drawdown_pct: float = 0.0
        if pnl_rows:
            pnl_arr = np.array([r["pnl_pct"] for r in pnl_rows])
            std = float(np.std(pnl_arr))
            if std > 1e-9 and len(pnl_arr) > 1:
                sharpe_30d = round(float(np.mean(pnl_arr)) / std * np.sqrt(252), 2)
            navs = [r["nav"] for r in pnl_rows]
            if navs:
                peak = max(navs)
                drawdown_pct = round((navs[-1] - peak) / peak * 100, 2) if peak > 0 else 0.0

        live_strategies.append({
            "id": sid,
            "name": strat.get("name", sid),
            "type": strat.get("type", "custom"),
            "allocation_pct": lc.get("allocation_pct", 0.0),
            "sharpe_30d": sharpe_30d,
            "drawdown_pct": drawdown_pct,
        })

    total_live_alloc = sum(lc.get("allocation_pct", 0) for lc in live_lcs)

    return {
        "pipeline": pipeline,
        "total_strategies": len(lifecycles),
        "live_allocation_pct": round(total_live_alloc, 4),
        "recent_transitions": recent,
        "live_strategies": live_strategies,
    }


# ── Strategies CRUD ───────────────────────────────────────────────────────────

@quant_router.get("/strategies")
def list_strategies(status: str | None = Query(default=None)):
    all_strats = database.get_strategies(status=status)
    lc_map = {lc["strategy_id"]: lc for lc in database.get_all_lifecycles(status=status)}

    result = []
    for s in all_strats:
        sid = s["id"]
        bt_runs = database.get_backtest_runs(strategy_id=sid, limit=1)
        last_bt = bt_runs[0] if bt_runs else None
        result.append(_enrich_strategy(s, lc_map.get(sid), last_bt))

    result.sort(key=lambda x: x["updated_at"] or "", reverse=True)
    return {"strategies": result, "total": len(result)}


@quant_router.get("/candidates/registry")
def list_candidate_registry(
    status: str | None = Query(default=None),
    limit: int = Query(default=200),
    include_failed_filter: bool = Query(default=False),
):
    """
    Candidate-centric Registry view — the autonomous pipeline's
    strategy_candidates joined with their strategy_lifecycles row.

    Two statuses are returned deliberately rather than collapsed into one:
    `status` (StrategyStatus — fine-grained pipeline stage: candidate/
    backtesting/paper/IBKR paper states/live_ready) and `lifecycle_status`
    (StrategyLifecycleState — coarser macro state: candidate/validating/
    paper/shadow/active/watchlist/degraded/paused/retired/archived, driven by
    AutonomousLifecycleManager). A strategy can be IB_PAPER_ACTIVE (status)
    while still lifecycle-wise SHADOW — that's not a contradiction, both
    facts are meaningful to an operator.
    """
    # Only apply the failed-filter exclusion when the caller isn't already
    # asking for a specific status — an explicit ?status=FAILED_FILTER
    # should still work.
    candidates = database.get_strategy_candidates(
        status=status, limit=limit,
        passed_only=(status is None and not include_failed_filter),
    )
    lc_map = {lc["strategy_id"]: lc for lc in database.get_all_lifecycles()}

    result = []
    for c in candidates:
        lc = lc_map.get(c["id"], {})
        warnings = c.get("filter_warnings") or []
        if isinstance(warnings, str):
            try:
                warnings = json.loads(warnings)
            except (json.JSONDecodeError, TypeError):
                warnings = []
        result.append({
            "id": c["id"],
            "name": c.get("name"),
            "universe": c.get("universe"),
            "status": c.get("status"),
            "lifecycle_status": lc.get("status"),
            "has_warnings": c.get("candidate_classification") == "PASSED_WITH_WARNINGS",
            "warning_reasons": warnings,
            "sharpe": _safe_float(c.get("sharpe")),
            "cagr": _safe_float(c.get("cagr")),
            "max_drawdown": _safe_float(c.get("max_drawdown")),
            "ranking_score": _safe_float(c.get("ranking_score")),
            "created_at": c.get("created_at"),
            "updated_at": lc.get("updated_at"),
        })
    return {"candidates": result, "total": len(result)}


@quant_router.post("/strategies", status_code=201)
def create_strategy(req: CreateStrategyRequest):
    params = dict(req.parameters)
    params["description"] = req.description
    params["universe"] = req.universe

    sid = database.upsert_strategy(
        name=req.name,
        strategy_type=req.type,
        parameters=params,
        status="research",
    )
    _governor().register(strategy_id=sid, name=req.name)
    return {"id": sid, "name": req.name, "status": "research"}


@quant_router.get("/strategies/{strategy_id}")
def get_strategy(strategy_id: str):
    strats = database.get_strategies()
    s = next((x for x in strats if x["id"] == strategy_id), None)
    if not s:
        raise HTTPException(status_code=404, detail="Strategy not found")

    lc = database.get_lifecycle(strategy_id)
    bt_runs = database.get_backtest_runs(strategy_id=strategy_id, limit=10)
    pnl_history = database.get_strategy_pnl(strategy_id, days=90)
    transitions = database.get_recent_transitions(strategy_id=strategy_id, limit=20)

    enriched = _enrich_strategy(s, lc, bt_runs[0] if bt_runs else None)
    enriched["backtest_runs"] = [
        {
            "id": r["id"],
            "run_at": r["run_at"],
            "data_start": r["data_start"],
            "data_end": r["data_end"],
            "metrics": _parse_json(r.get("metrics", "{}")),
            "is_valid": bool(r.get("is_valid")),
        }
        for r in bt_runs
    ]
    enriched["pnl_history"] = sorted(pnl_history, key=lambda r: r["date"])
    enriched["transitions"] = transitions
    return enriched


@quant_router.patch("/strategies/{strategy_id}/transition")
def transition_strategy(strategy_id: str, req: TransitionRequest):
    try:
        target = StrategyStatus(req.to_status)
    except ValueError:
        raise HTTPException(status_code=400,
                            detail=f"Unknown status: {req.to_status}")
    try:
        new_state = _governor().transition(
            strategy_id=strategy_id,
            to_status=target,
            reason=req.reason,
            by=req.by,
        )
        return {
            "strategy_id": strategy_id,
            "new_status": new_state.status.value,
            "reason": req.reason,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@quant_router.delete("/strategies/{strategy_id}")
def retire_strategy(strategy_id: str, reason: str = Query(default="Manually retired")):
    try:
        _governor().retire(strategy_id, reason=reason, by="user")
        return {"strategy_id": strategy_id, "status": "retired"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Alpha rankings ────────────────────────────────────────────────────────────

@quant_router.get("/alpha/rankings")
def get_alpha_rankings(universe: str = Query(default="nasdaq100"), top_n: int = Query(default=20)):
    latest_run = database.get_latest_scanner_run()
    if latest_run:
        rows = database.get_scanner_rankings(latest_run["id"])
        ranked = sorted(rows, key=lambda r: r["rank"])[:top_n]
        if ranked:
            return {"rankings": ranked, "source": "db_cache", "universe": universe,
                    "run_at": latest_run.get("run_at")}
    return {"rankings": [], "source": "none", "universe": universe,
            "message": "No rankings cached — POST /api/quant/alpha/run to generate"}


@quant_router.post("/alpha/run")
def run_alpha(req: AlphaRunRequest):
    scanner = DailyScanner(persist=True)
    try:
        results = scanner.scan(
            universe_name=req.universe,
            top_n=req.top_n,
            weight_overrides=req.factor_weights,
        )
    except Exception as exc:
        logger.exception("Alpha run failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "rankings": [r.to_dict() for r in results],
        "universe": req.universe,
        "top_n": req.top_n,
        "factor_weights": req.factor_weights,
        "generated_at": now_syd_iso(),
    }


# ── Portfolio construction ────────────────────────────────────────────────────

_METHODS = {
    "equal_weight": "Equal Weight — 1/N allocation",
    "risk_parity": "Risk Parity — equal risk contribution",
    "volatility_target": "Volatility Target — scale to target vol",
    "kelly": "Kelly Criterion — fractional Kelly",
    "mvo": "Mean-Variance Optimisation — maximum Sharpe",
}


@quant_router.get("/portfolio/methods")
def get_portfolio_methods():
    return {"methods": [{"id": k, "label": v} for k, v in _METHODS.items()]}


@quant_router.post("/portfolio/construct")
def construct_portfolio(req: ConstructRequest):
    if not req.symbols:
        raise HTTPException(status_code=400, detail="symbols list is empty")
    if len(req.symbols) > 50:
        raise HTTPException(status_code=400, detail="max 50 symbols per request")

    # Fetch price data
    try:
        raw = yf.download(
            req.symbols,
            period=f"{req.lookback_days + 30}d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            raise HTTPException(status_code=404, detail="No price data returned from yfinance")

        # Handle single-ticker case (no MultiIndex)
        if len(req.symbols) == 1:
            prices = raw["Close"].to_frame(name=req.symbols[0]) if "Close" in raw else raw
        else:
            prices = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw

        prices = prices.dropna(how="all")

        # Keep only requested symbols that have data
        available = [s for s in req.symbols if s in prices.columns]
        if not available:
            raise HTTPException(status_code=404, detail="None of the requested symbols have price data")

        prices = prices[available]
        returns = prices.pct_change().dropna(how="all")

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Price fetch failed")
        raise HTTPException(status_code=500, detail=f"Price fetch failed: {exc}")

    # Construct portfolio
    cfg = {
        "portfolio": {
            "method": req.method,
            "target_volatility": req.target_vol,
            "kelly_fraction": req.kelly_fraction,
            "max_position_pct": req.max_position_pct,
            "min_position_pct": req.min_position_pct,
            "rebalance_threshold": 0.05,
        }
    }
    try:
        constructor = PortfolioConstructor(cfg)
        allocation = constructor.allocate(available, returns, req.expected_returns)
    except Exception as exc:
        logger.exception("Portfolio construction failed")
        raise HTTPException(status_code=500, detail=f"Construction failed: {exc}")

    # Compute portfolio-level expected metrics for display
    w_arr = np.array([allocation.weights.get(s, 0) for s in available])
    cov = returns[available].cov().values * 252 + np.eye(len(available)) * 1e-6
    mu_arr = returns[available].mean().values * 252

    portfolio_vol = float(np.sqrt(w_arr @ cov @ w_arr))
    expected_return = float(mu_arr @ w_arr)
    sharpe = (expected_return - 0.05) / portfolio_vol if portfolio_vol > 1e-9 else 0.0

    meta = dict(allocation.metadata)
    meta.update({
        "portfolio_vol_annualised": round(portfolio_vol * 100, 2),
        "expected_return_annualised": round(expected_return * 100, 2),
        "expected_sharpe": round(sharpe, 2),
        "symbols_used": len(available),
        "symbols_requested": len(req.symbols),
        "lookback_days": req.lookback_days,
    })

    return {
        "method": allocation.method,
        "weights": {k: round(v, 4) for k, v in allocation.weights.items()},
        "metadata": {
            k: (round(v * 100, 2) if isinstance(v, float) and k not in ("expected_sharpe", "scale_factor", "kelly_fraction") else v)
            for k, v in meta.items()
        },
        "top_positions": [[s, round(w, 4)] for s, w in allocation.top_positions(10)],
        "computed_at": now_syd_iso(),
    }
