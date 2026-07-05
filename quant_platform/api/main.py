"""
FastAPI backend for the Next.js dashboard.

Endpoints
─────────
  GET  /api/status              Platform health + last run info
  GET  /api/portfolio           Current NAV, positions, equity history
  GET  /api/portfolio/history   Daily NAV history for charting
  GET  /api/risk                Latest risk report
  GET  /api/risk/history        Risk metrics over time

  GET  /api/research            All backtest runs summary
  GET  /api/research/{id}       Single backtest detail
  POST /api/research/run        Trigger a new backtest
  GET  /api/research/wfo        WFO results list

  GET  /api/factors             Latest factor scores and rankings
  GET  /api/factors/history     Factor score history

  GET  /api/signals             Recent signals
  GET  /api/trades              Trade journal

  POST /api/ml/train            Trigger ML model training
  GET  /api/ml/predictions      Latest ML predictions

  POST /api/ai/discover         Trigger AI strategy discovery session
"""

import asyncio
import json
import logging
import math
import os
import sys
from pathlib import Path as _Path

try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(_Path(__file__).parents[2] / ".env")
except ImportError:
    pass
import traceback
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..core import cache, database
from ..core.timeutils import now_syd_iso, today_syd
from ..core.logging_utils import configure_sydney_logging
from ..execution.safety import load_kill_switch_from_db
from ..autonomous.scheduler import get_scheduler
from .alpha_gen_router import alpha_gen_router
# from .autonomous_router import autonomous_router  # intentionally unmounted, see below
from .crypto_router import crypto_router
from .discovery_router import discovery_router
from .paper_router import paper_router, scanner_router
from .portfolio_router import portfolio_router
from .quant_router import quant_router
from .regime_router import regime_router
from .alpha_factory_router import router as alpha_factory_router
from .readiness_router import router as readiness_router
from .safety_router import router as safety_router
from .shadow_router import router as shadow_router
from .allocator_router import router as allocator_router
from .rebalancer_router import router as rebalancer_router
from .governance_router import router as governance_router
from .fund_router import router as fund_router
from .ibkr_router import router as ibkr_router
from .strategy_discovery_router import router as strategy_discovery_router
from .paper_trading_router import router as paper_trading_router
from .autonomous_os_router import router as autonomous_os_router
from .portfolio_risk_router import router as portfolio_risk_router

configure_sydney_logging(level=os.environ.get("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger(__name__)

_CONFIG: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _CONFIG
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        _CONFIG = yaml.safe_load(config_path.read_text())
        database.init(_CONFIG["platform"]["database"])
        load_kill_switch_from_db()
        logger.info("Platform initialised from %s", config_path)
    database.recover_stale_jobs(max_minutes=120)
    # ENABLE_SCHEDULER=0 lets an EC2 deployment run the scheduler as its own
    # container/process (docker-compose "autonomous-scheduler" service) while
    # this "api" process serves HTTP only — avoids two redundant scheduler
    # loops polling the same DB. Defaults on (single-process dev/local mode).
    scheduler_enabled = os.environ.get("ENABLE_SCHEDULER", "1") != "0"
    if scheduler_enabled:
        await get_scheduler().start()
    yield
    if scheduler_enabled:
        await get_scheduler().stop()


app = FastAPI(
    title="Quant Platform API",
    version="1.0.0",
    description="Institutional quantitative investment platform",
    lifespan=lifespan,
)

# CORS_ALLOWED_ORIGINS lets an EC2 deployment allow its public dashboard URL
# (e.g. "http://<EC2_PUBLIC_IP>:3000") in addition to the local dev origins,
# since the browser enforces CORS based on the origin it's actually loaded from.
_extra_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", *_extra_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(paper_router)
app.include_router(scanner_router)
app.include_router(crypto_router)
app.include_router(quant_router)
app.include_router(alpha_gen_router)
# Phase 2 routers
app.include_router(discovery_router)
app.include_router(regime_router)
app.include_router(portfolio_router)
# autonomous_router (P5 AutonomousResearchAgent / research_loop.py) is
# intentionally NOT mounted — it's a superseded prototype with no frontend
# UI that independently writes into the legacy `strategies` table on its own
# schedule, disconnected from the orchestrator.py pipeline that's now the
# single autonomous system. Left unmounted rather than deleted in case it's
# wanted again later.
# app.include_router(autonomous_router)
# Phase 1 — live readiness
app.include_router(safety_router)
app.include_router(shadow_router)
app.include_router(readiness_router)
# Phase 2 — alpha factory
app.include_router(alpha_factory_router)
# Phase 3 — portfolio management & governance
app.include_router(allocator_router)
app.include_router(rebalancer_router)
app.include_router(governance_router)
app.include_router(fund_router)
# IBKR Client Portal integration (paper accounts only)
app.include_router(ibkr_router)
# Strategy Discovery — automated generation, backtest, filter, rank
app.include_router(strategy_discovery_router)
# Paper Trading Phase 4 — forward simulation of strategy candidates (no broker)
app.include_router(paper_trading_router)
# Autonomous OS Phase 4 — rule-based daily pipeline orchestration
app.include_router(autonomous_os_router)
app.include_router(portfolio_risk_router)


# ── Status ────────────────────────────────────────────────────────────────────

@app.get("/api/status")
def get_status():
    key = "status:latest"
    cached = cache.get(key)
    if cached:
        return cached
    risk = database.get_latest_risk_snapshot()
    runs = database.get_backtest_runs(limit=1)
    factor_date = database.get_latest_factor_date()
    result = {
        "status": "ok",
        "trading_halted": risk.get("is_halted", False) if risk else False,
        "halt_reason": risk.get("halt_reason") if risk else None,
        "last_backtest": runs[0].get("run_at") if runs else None,
        "last_factor_update": factor_date,
    }
    cache.set(key, result, ttl=30)
    return result


# ── Portfolio ─────────────────────────────────────────────────────────────────

@app.get("/api/portfolio")
def get_portfolio():
    key = "portfolio:latest"
    cached = cache.get(key)
    if cached:
        return cached
    history = database.get_portfolio_history(limit=1)
    if not history:
        return {"nav": 0, "cash": 0, "positions": {}, "metrics": {}}
    latest = history[0]
    result = {
        "nav": latest["nav"],
        "cash": latest["cash"],
        "num_positions": latest["num_positions"],
        "allocation_method": latest["allocation_method"],
        "allocations": latest["allocations"],
        "metrics": latest["metrics"],
        "as_of": latest["date"],
    }
    cache.set(key, result, ttl=60)
    return result


@app.get("/api/portfolio/history")
def get_portfolio_history(limit: int = 252):
    key = f"portfolio:history:{limit}"
    cached = cache.get(key)
    if cached:
        return cached
    rows = database.get_portfolio_history(limit=limit)
    result = {
        "points": [
            {"date": r["date"], "nav": r["nav"], "cash": r["cash"]}
            for r in reversed(rows)
        ]
    }
    cache.set(key, result, ttl=300)
    return result


# ── Risk ──────────────────────────────────────────────────────────────────────

@app.get("/api/risk")
def get_risk():
    key = "risk:latest"
    cached = cache.get(key)
    if cached:
        return cached
    snap = database.get_latest_risk_snapshot()
    if not snap:
        return {"message": "No risk snapshots found"}
    cache.set(key, snap, ttl=60)
    return snap


# ── Research ──────────────────────────────────────────────────────────────────

@app.get("/api/research")
def get_research_runs(limit: int = 50):
    key = f"research:list:{limit}"
    cached = cache.get(key)
    if cached:
        return cached
    runs = database.get_backtest_runs(limit=limit)
    result = {
        "runs": [
            {
                "id": r["id"],
                "strategy_id": r["strategy_id"],
                "run_at": r["run_at"],
                "data_start": r["data_start"],
                "data_end": r["data_end"],
                "is_valid": r["is_valid"],
                "metrics": r["metrics"],
            }
            for r in runs
        ]
    }
    cache.set(key, result, ttl=120)
    return result


@app.get("/api/research/{run_id}")
def get_research_run(run_id: str):
    key = f"research:run:{run_id}"
    cached = cache.get(key)
    if cached:
        return cached
    match = database.get_backtest_run_by_id(run_id)
    if not match:
        raise HTTPException(status_code=404, detail="Run not found")
    cache.set(key, match, ttl=86400)   # backtest results are immutable
    return match


class BacktestRequest(BaseModel):
    strategy_type: str
    symbols: list[str]
    params: dict = {}
    days: int = 756


@app.post("/api/research/run")
def trigger_backtest(req: BacktestRequest):
    try:
        from ..research.strategy_lab import StrategyLab
        from ..strategies.registry import REGISTRY

        if req.strategy_type not in REGISTRY:
            raise HTTPException(status_code=400, detail=f"Unknown strategy: {req.strategy_type}")

        lab = StrategyLab(_CONFIG)
        data = lab.fetch_data(req.symbols, days=req.days)
        result = lab.backtest(REGISTRY[req.strategy_type], data, params=req.params)

        return {
            "strategy": result.strategy_name,
            "is_valid": result.is_valid,
            "metrics": result.metrics.to_dict(),
            "validation_notes": result.validation_notes,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e)) from e


# ── Factors ───────────────────────────────────────────────────────────────────

@app.get("/api/factors")
def get_factors(limit: int = 50):
    key = f"factors:latest:{limit}"
    cached = cache.get(key)
    if cached:
        return cached
    date = database.get_latest_factor_date()
    if not date:
        return {"date": None, "scores": []}
    scores = database.get_factor_scores(date)
    result = {"date": date, "scores": scores[:limit]}
    cache.set(key, result, ttl=3600)   # factor scores change once per trading day
    return result


# ── Live prices (from Redis) ──────────────────────────────────────────────────

@app.get("/api/prices")
def get_live_prices():
    """Return the latest market prices pushed by the live trader."""
    return {"prices": cache.get_prices()}


# ── Signals & trades ──────────────────────────────────────────────────────────

@app.get("/api/signals")
def get_signals():
    key = "signals:recent"
    cached = cache.get(key)
    if cached:
        return cached
    with database._connect() as conn:
        rows = conn.execute(
            "SELECT * FROM signals ORDER BY generated_at DESC LIMIT 100"
        ).fetchall()
    result = {"signals": [dict(r) for r in rows]}
    cache.set(key, result, ttl=30)
    return result


@app.get("/api/trades")
def get_trades(limit: int = 100):
    key = f"trades:recent:{limit}"
    cached = cache.get(key)
    if cached:
        return cached
    with database._connect() as conn:
        rows = conn.execute(
            "SELECT * FROM trades ORDER BY executed_at DESC LIMIT ?", (limit,)
        ).fetchall()
    result = {"trades": [dict(r) for r in rows]}
    cache.set(key, result, ttl=30)
    return result


# ── ML ────────────────────────────────────────────────────────────────────────

class MLTrainRequest(BaseModel):
    symbols: list[str]
    days: int = 756


@app.post("/api/ml/train")
def trigger_ml_train(req: MLTrainRequest):
    try:
        from ..ml.pipeline import MLPipeline
        from ..research.strategy_lab import StrategyLab

        lab = StrategyLab(_CONFIG)
        data = lab.fetch_data(req.symbols, days=req.days)
        pipeline = MLPipeline(_CONFIG)
        result = pipeline.train(data)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ── AI Discovery ──────────────────────────────────────────────────────────────

class AIDiscoverRequest(BaseModel):
    symbols: list[str]
    market_context: str = ""
    days: int = 756


@app.post("/api/ai/discover")
def trigger_ai_discovery(req: AIDiscoverRequest):
    try:
        from ..ai.research_agent import AIResearchAgent
        from ..research.strategy_lab import StrategyLab
        from ..strategies.registry import REGISTRY

        lab = StrategyLab(_CONFIG)
        agent = AIResearchAgent(_CONFIG, REGISTRY, lab)
        results = agent.discover(req.symbols, req.market_context, req.days)
        return {
            "total": len(results),
            "approved": sum(1 for r in results if r.verdict == "APPROVED"),
            "results": [
                {
                    "name": r.hypothesis.name,
                    "type": r.hypothesis.strategy_type,
                    "verdict": r.verdict,
                    "score": r.overall_score,
                    "oos_sharpe": r.wfo_summary.get("oos_metrics", {}).get("sharpe", 0),
                    "rejection_reasons": r.rejection_reasons,
                }
                for r in results
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ── Live Trader ───────────────────────────────────────────────────────────────

_trader_lock = asyncio.Lock()
_last_run: dict = {"status": "never", "output": "", "error": "", "finished_at": None}


async def _trader_background_task() -> None:
    """Run the live trader subprocess in the background, holding the lock."""
    global _last_run
    project_root = Path(__file__).parent.parent.parent
    venv_python = project_root / ".venv" / "bin" / "python3"
    executable = str(venv_python) if venv_python.exists() else sys.executable
    async with _trader_lock:
        _last_run = {"status": "running", "output": "", "error": "", "finished_at": None}
        try:
            proc = await asyncio.create_subprocess_exec(
                executable, "-m", "live_trader.main",
                cwd=project_root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=300)
            except TimeoutError:
                proc.kill()
                _last_run = {
                    "status": "error",
                    "output": "",
                    "error": "Trader run timed out after 5 minutes",
                    "finished_at": now_syd_iso(),
                }
                return
            output = stdout.decode(errors="replace")
            if proc.returncode != 0:
                _last_run = {
                    "status": "error",
                    "output": output[-4000:],
                    "error": f"Process exited with code {proc.returncode}",
                    "finished_at": now_syd_iso(),
                }
            else:
                _last_run = {
                    "status": "ok",
                    "output": output[-4000:],
                    "error": "",
                    "finished_at": now_syd_iso(),
                }
        except Exception:
            _last_run = {
                "status": "error",
                "output": "",
                "error": traceback.format_exc(),
                "finished_at": now_syd_iso(),
            }


@app.post("/api/trader/run")
async def run_trader():
    if _trader_lock.locked():
        raise HTTPException(status_code=409, detail="A trader run is already in progress")
    asyncio.create_task(_trader_background_task())
    return {"status": "started", "message": "Trader run started in background"}


@app.get("/api/trader/status")
async def trader_status():
    return {"running": _trader_lock.locked(), "last_run": _last_run}


# ── Backtest helpers ──────────────────────────────────────────────────────────

def _bt_safe_round(v, digits: int = 4):
    try:
        f = float(v)
        return None if math.isnan(f) else round(f, digits)
    except (TypeError, ValueError):
        return None


_BT_INDICATOR_COLS: frozenset[str] = frozenset({
    "short_ma", "long_ma", "rsi", "bb_upper", "bb_mid", "bb_lower", "past_close",
    "supertrend", "dc_upper", "dc_lower", "dc_mid", "atr",
    "vwap", "vwap_upper", "vwap_lower", "rsi3", "connors_rsi",
})

_BT_CATALOG: list[dict] = [
    {"id": "ma_crossover",       "name": "MA Crossover",        "params": {"short_window": 10, "long_window": 30},                                                          "category": "Trend Following"},
    {"id": "momentum",           "name": "Momentum",            "params": {"lookback_days": 20},                                                                             "category": "Trend Following"},
    {"id": "turtle_trading",     "name": "Turtle Trading",      "params": {"entry_period": 20, "exit_period": 10},                                                           "category": "Trend Following"},
    {"id": "donchian_channel",   "name": "Donchian Channel",    "params": {"period": 20},                                                                                    "category": "Trend Following"},
    {"id": "supertrend",         "name": "SuperTrend",          "params": {"atr_period": 10, "multiplier": 3.0},                                                             "category": "Trend Following"},
    {"id": "atr_breakout",       "name": "ATR Breakout",        "params": {"atr_period": 14, "breakout_mult": 1.5},                                                          "category": "Volatility"},
    {"id": "rsi_mean_reversion", "name": "RSI Mean Reversion",  "params": {"rsi_period": 14, "oversold": 30.0, "overbought": 70.0},                                         "category": "Mean Reversion"},
    {"id": "bollinger_bands",    "name": "Bollinger Bands",     "params": {"window": 20, "num_std": 2.0},                                                                    "category": "Mean Reversion"},
    {"id": "connors_rsi",        "name": "Connors RSI",         "params": {"rsi3_period": 3, "streak_period": 2, "rank_period": 100, "oversold": 20.0, "overbought": 70.0}, "category": "Mean Reversion"},
    {"id": "vwap_reversion",     "name": "VWAP Mean Reversion", "params": {"vwap_period": 20, "band_mult": 1.5},                                                             "category": "Mean Reversion"},
]


def _bt_load_df(sym: str, start_dt: str, end_dt: str) -> pd.DataFrame:
    df_raw = yf.Ticker(sym).history(start=start_dt, end=end_dt, interval="1d")
    if df_raw.empty:
        return df_raw
    cols = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in df_raw.reset_index().columns]
    df = df_raw.reset_index()[cols].dropna(subset=["Close"])
    if df["Date"].dt.tz is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)
    # ensure OHLCV columns exist (fill with Close if missing)
    for col in ["High", "Low", "Volume"]:
        if col not in df.columns:
            df[col] = df["Close"]
    return df.sort_values("Date").reset_index(drop=True)


def _rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    ag = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    al = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + ag / (al + 1e-9)))


def _atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, lo, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _supertrend_arrays(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                       atr: np.ndarray, multiplier: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    hl2 = (high + low) / 2
    basic_up = hl2 + multiplier * atr
    basic_lo = hl2 - multiplier * atr
    final_up = basic_up.copy()
    final_lo = basic_lo.copy()
    st = np.full(n, np.nan)
    direction = np.ones(n)
    for i in range(1, n):
        final_up[i] = basic_up[i] if basic_up[i] < final_up[i-1] or close[i-1] > final_up[i-1] else final_up[i-1]
        final_lo[i] = basic_lo[i] if basic_lo[i] > final_lo[i-1] or close[i-1] < final_lo[i-1] else final_lo[i-1]
        if np.isnan(st[i-1]):
            direction[i] = 1.0
        elif st[i-1] == final_up[i-1]:
            direction[i] = -1.0 if close[i] <= final_up[i] else 1.0
        else:
            direction[i] = 1.0 if close[i] >= final_lo[i] else -1.0
        st[i] = final_lo[i] if direction[i] == 1.0 else final_up[i]
    return st, direction


def _bt_apply_strategy(df: pd.DataFrame, strategy: str, params: dict) -> pd.DataFrame:
    df = df.copy()
    if strategy == "ma_crossover":
        sw = int(params.get("short_window", 10))
        lw = int(params.get("long_window", 30))
        df["short_ma"] = df["Close"].rolling(sw).mean()
        df["long_ma"]  = df["Close"].rolling(lw).mean()
        df["signal"]   = (df["short_ma"] > df["long_ma"]).astype(int).diff().fillna(0).astype(int)

    elif strategy == "rsi_mean_reversion":
        period     = int(params.get("rsi_period", 14))
        oversold   = float(params.get("oversold", 30))
        overbought = float(params.get("overbought", 70))
        df["rsi"]    = _rsi_series(df["Close"], period)
        prev         = df["rsi"].shift(1)
        df["signal"] = 0
        df.loc[(prev <= oversold)   & (df["rsi"] > oversold),   "signal"] = 1
        df.loc[(prev >= overbought) & (df["rsi"] < overbought), "signal"] = -1

    elif strategy == "bollinger_bands":
        window  = int(params.get("window", 20))
        num_std = float(params.get("num_std", 2.0))
        df["bb_mid"]   = df["Close"].rolling(window).mean()
        std            = df["Close"].rolling(window).std()
        df["bb_upper"] = df["bb_mid"] + num_std * std
        df["bb_lower"] = df["bb_mid"] - num_std * std
        prev = df["Close"].shift(1)
        df["signal"] = 0
        df.loc[(prev >= df["bb_lower"].shift(1)) & (df["Close"] < df["bb_lower"]), "signal"] = 1
        df.loc[(prev <= df["bb_upper"].shift(1)) & (df["Close"] > df["bb_upper"]), "signal"] = -1

    elif strategy == "momentum":
        lookback         = int(params.get("lookback_days", 20))
        df["past_close"] = df["Close"].shift(lookback)
        df["signal"]     = (df["Close"] > df["past_close"]).astype(int).diff().fillna(0).astype(int)

    elif strategy == "turtle_trading":
        entry = int(params.get("entry_period", 20))
        exit_ = int(params.get("exit_period", 10))
        df["dc_upper"] = df["High"].rolling(entry).max()
        df["dc_lower"] = df["Low"].rolling(exit_).min()
        df["dc_mid"]   = (df["dc_upper"] + df["dc_lower"]) / 2
        up   = df["Close"] > df["dc_upper"].shift(1)
        down = df["Close"] < df["dc_lower"].shift(1)
        df["signal"] = 0
        df.loc[up   & ~up.shift(1).fillna(False),   "signal"] = 1
        df.loc[down & ~down.shift(1).fillna(False),  "signal"] = -1

    elif strategy == "donchian_channel":
        period = int(params.get("period", 20))
        df["dc_upper"] = df["High"].rolling(period).max()
        df["dc_lower"] = df["Low"].rolling(period).min()
        df["dc_mid"]   = (df["dc_upper"] + df["dc_lower"]) / 2
        above = df["Close"] > df["dc_upper"].shift(1)
        below = df["Close"] < df["dc_lower"].shift(1)
        df["signal"] = 0
        df.loc[above & ~above.shift(1).fillna(False), "signal"] = 1
        df.loc[below & ~below.shift(1).fillna(False), "signal"] = -1

    elif strategy == "supertrend":
        period     = int(params.get("atr_period", 10))
        multiplier = float(params.get("multiplier", 3.0))
        df["atr"]  = _atr_series(df, period)
        atr_arr    = df["atr"].values
        st_arr, dir_arr = _supertrend_arrays(
            df["High"].values, df["Low"].values, df["Close"].values, atr_arr, multiplier
        )
        df["supertrend"] = st_arr
        direction        = pd.Series(dir_arr, index=df.index)
        df["signal"]     = direction.diff().fillna(0).clip(-1, 1).astype(int)

    elif strategy == "connors_rsi":
        rsi3_period   = int(params.get("rsi3_period", 3))
        streak_period = int(params.get("streak_period", 2))
        rank_period   = int(params.get("rank_period", 100))
        oversold      = float(params.get("oversold", 20))
        overbought    = float(params.get("overbought", 70))
        df["rsi3"]    = _rsi_series(df["Close"], rsi3_period)
        ret_vals      = df["Close"].pct_change().values
        streak_vals   = np.zeros(len(df))
        for i in range(1, len(df)):
            r = ret_vals[i]
            s = streak_vals[i - 1]
            if r > 0:
                streak_vals[i] = s + 1 if s > 0 else 1
            elif r < 0:
                streak_vals[i] = s - 1 if s < 0 else -1
        streak        = pd.Series(streak_vals, index=df.index)
        rsi_streak    = _rsi_series(streak, streak_period)
        pct_rank      = df["Close"].pct_change().rolling(rank_period).apply(
            lambda x: float((x[:-1] < x[-1]).sum()) / max(len(x) - 1, 1) * 100,
            raw=True,
        )
        df["connors_rsi"] = (df["rsi3"] + rsi_streak + pct_rank) / 3
        prev              = df["connors_rsi"].shift(1)
        df["signal"]      = 0
        df.loc[(prev <= oversold)   & (df["connors_rsi"] > oversold),   "signal"] = 1
        df.loc[(prev >= overbought) & (df["connors_rsi"] < overbought), "signal"] = -1

    elif strategy == "vwap_reversion":
        period    = int(params.get("vwap_period", 20))
        band_mult = float(params.get("band_mult", 1.5))
        typical   = (df["High"] + df["Low"] + df["Close"]) / 3
        vol       = df["Volume"].replace(0, np.nan).fillna(1)
        df["vwap"]       = (typical * vol).rolling(period).sum() / vol.rolling(period).sum()
        std              = typical.rolling(period).std()
        df["vwap_upper"] = df["vwap"] + band_mult * std
        df["vwap_lower"] = df["vwap"] - band_mult * std
        prev = df["Close"].shift(1)
        df["signal"] = 0
        df.loc[(prev >= df["vwap_lower"].shift(1)) & (df["Close"] < df["vwap_lower"]), "signal"] = 1
        df.loc[(prev <= df["vwap_upper"].shift(1)) & (df["Close"] > df["vwap_upper"]), "signal"] = -1

    elif strategy == "atr_breakout":
        atr_period    = int(params.get("atr_period", 14))
        breakout_mult = float(params.get("breakout_mult", 1.5))
        df["atr"]     = _atr_series(df, atr_period)
        upper = df["Close"].rolling(atr_period).max().shift(1) + breakout_mult * df["atr"].shift(1)
        lower = df["Close"].rolling(atr_period).min().shift(1) - breakout_mult * df["atr"].shift(1)
        above = df["Close"] > upper
        below = df["Close"] < lower
        df["signal"] = 0
        df.loc[above & ~above.shift(1).fillna(False), "signal"] = 1
        df.loc[below & ~below.shift(1).fillna(False), "signal"] = -1

    else:
        raise HTTPException(status_code=400, detail=f"Unknown strategy: {strategy!r}")
    return df


def _bt_simulate(
    df: pd.DataFrame, initial_capital: float, commission: float, slippage: float,
    stop_loss_pct: float = 0.0, take_profit_pct: float = 0.0,
) -> tuple[list[dict], list[dict], list[dict]]:
    cash, shares, entry_price, entry_date = initial_capital, 0, 0.0, ""
    trades: list[dict]       = []
    equity_curve: list[dict] = []
    price_series: list[dict] = []

    for _, row in df.iterrows():
        date_str = str(row["Date"])[:10]
        close    = float(row["Close"])
        signal   = int(row.get("signal", 0))

        # Risk management: stop-loss and take-profit override strategy signal
        if shares > 0 and entry_price > 0:
            curr_ret = (close - entry_price) / entry_price
            if stop_loss_pct > 0 and curr_ret <= -stop_loss_pct:
                signal = -1
            elif take_profit_pct > 0 and curr_ret >= take_profit_pct:
                signal = -1

        if signal == 1 and shares == 0:
            exec_p     = close * (1 + slippage)
            comm       = cash * commission
            new_shares = int((cash - comm) / exec_p)
            if new_shares > 0:
                cash       -= new_shares * exec_p + comm
                shares      = new_shares
                entry_price = exec_p
                entry_date  = date_str

        elif signal == -1 and shares > 0:
            exec_p  = close * (1 - slippage)
            gross   = shares * exec_p
            net     = gross - gross * commission
            cash   += net
            pnl     = net - shares * entry_price
            ret_pct = pnl / (shares * entry_price) * 100 if entry_price > 0 else 0.0
            trades.append({
                "entry_date":  entry_date, "exit_date":   date_str,
                "entry_price": round(entry_price, 4), "exit_price": round(exec_p, 4),
                "shares": shares, "pnl": round(pnl, 2), "return_pct": round(ret_pct, 4),
            })
            shares = 0

        equity_curve.append({"date": date_str, "portfolio_value": round(cash + shares * close, 2)})
        ps: dict = {"date": date_str, "price": round(close, 4)}
        for col in _BT_INDICATOR_COLS:
            if col in df.columns:
                ps[col] = _bt_safe_round(row[col])
        price_series.append(ps)

    if shares > 0:
        last    = df.iloc[-1]
        exec_p  = float(last["Close"]) * (1 - slippage)
        gross   = shares * exec_p
        net     = gross - gross * commission
        cash   += net
        pnl     = net - shares * entry_price
        ret_pct = pnl / (shares * entry_price) * 100 if entry_price > 0 else 0.0
        trades.append({
            "entry_date":  entry_date, "exit_date": str(last["Date"])[:10],
            "entry_price": round(entry_price, 4), "exit_price": round(exec_p, 4),
            "shares": shares, "pnl": round(pnl, 2), "return_pct": round(ret_pct, 4),
            "open_at_end": True,
        })

    return equity_curve, price_series, trades


def _bt_metrics(equity_curve: list[dict], trades: list[dict]) -> dict:
    from datetime import datetime as _dt
    values  = np.array([e["portfolio_value"] for e in equity_curve], dtype=float)
    sv, ev  = float(values[0]), float(values[-1])
    tot     = (ev - sv) / sv
    days    = max(1, (_dt.fromisoformat(equity_curve[-1]["date"]) -
                      _dt.fromisoformat(equity_curve[0]["date"])).days)
    cagr    = (1 + tot) ** (365.0 / days) - 1
    dr      = np.diff(values) / values[:-1]
    vol     = float(dr.std() * math.sqrt(252)) if len(dr) > 1 else 0.0
    sharpe  = float(dr.mean() / dr.std() * math.sqrt(252)) if len(dr) > 1 and dr.std() > 0 else 0.0
    down    = dr[dr < 0]
    sortino = float(dr.mean() / down.std() * math.sqrt(252)) if len(down) > 1 and down.std() > 0 else 0.0
    rl_max  = np.maximum.accumulate(values)
    dd_pct  = (values - rl_max) / rl_max
    max_dd  = float(dd_pct.min())
    calmar  = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ulcer   = float(math.sqrt(float(np.mean(dd_pct ** 2)))) * 100
    recovery = float(tot / abs(max_dd)) if max_dd < 0 else 0.0
    winners = [t for t in trades if t["pnl"] > 0]
    losers  = [t for t in trades if t["pnl"] < 0]
    wr      = len(winners) / len(trades) * 100 if trades else 0.0
    g_profit = sum(t["pnl"] for t in winners) if winners else 0.0
    g_loss   = abs(sum(t["pnl"] for t in losers)) if losers else 0.0
    pf       = g_profit / g_loss if g_loss > 0 else 0.0
    avg_win  = float(np.mean([t["pnl"] for t in winners])) if winners else 0.0
    avg_loss = float(np.mean([t["pnl"] for t in losers]))  if losers  else 0.0
    expectancy = (wr / 100 * avg_win) + ((1 - wr / 100) * avg_loss) if trades else 0.0
    l_win  = max((t["pnl"] for t in trades), default=0.0)
    l_loss = min((t["pnl"] for t in trades), default=0.0)

    def _days_held(t: dict) -> int:
        try:
            return (_dt.fromisoformat(t["exit_date"]) - _dt.fromisoformat(t["entry_date"])).days
        except Exception:
            return 0

    avg_hold = float(np.mean([_days_held(t) for t in trades])) if trades else 0.0
    max_cw = max_cl = cw = cl = 0
    for t in trades:
        if t["pnl"] > 0:
            cw += 1
            cl = 0
        else:
            cl += 1
            cw = 0
        max_cw = max(max_cw, cw)
        max_cl = max(max_cl, cl)

    return {
        "start_value":           round(sv, 2),
        "end_value":             round(ev, 2),
        "total_return_pct":      round(tot * 100, 4),
        "cagr_pct":              round(cagr * 100, 4),
        "annualized_return_pct": round(cagr * 100, 4),
        "sharpe_ratio":          round(sharpe, 4),
        "sortino_ratio":         round(sortino, 4),
        "calmar_ratio":          round(calmar, 4),
        "max_drawdown_pct":      round(max_dd * 100, 4),
        "volatility_pct":        round(vol * 100, 4),
        "ulcer_index":           round(ulcer, 4),
        "recovery_factor":       round(recovery, 4),
        "num_trades":            len(trades),
        "win_rate_pct":          round(wr, 4),
        "profit_factor":         round(pf, 4),
        "expectancy":            round(expectancy, 2),
        "avg_winning_trade":     round(avg_win, 2),
        "avg_losing_trade":      round(avg_loss, 2),
        "largest_win":           round(l_win, 2),
        "largest_loss":          round(l_loss, 2),
        "avg_holding_days":      round(avg_hold, 1),
        "max_consec_wins":       max_cw,
        "max_consec_losses":     max_cl,
    }


def _rank_score(metrics: dict, mode: str) -> float:
    if mode == "sortino":
        return float(metrics.get("sortino_ratio", 0.0))
    if mode == "calmar":
        return float(metrics.get("calmar_ratio", 0.0))
    if mode == "cagr":
        return float(metrics.get("cagr_pct", 0.0))
    if mode == "profit_factor":
        return float(metrics.get("profit_factor", 0.0))
    if mode == "custom":
        sharpe   = float(metrics.get("sharpe_ratio", 0.0))
        cagr_v   = float(metrics.get("cagr_pct", 0.0)) / 100.0
        dd       = abs(float(metrics.get("max_drawdown_pct", -100.0))) / 100.0
        wr       = float(metrics.get("win_rate_pct", 0.0)) / 100.0
        dd_score = max(0.0, 1.0 - dd * 2)
        return 0.4 * sharpe + 0.3 * cagr_v * 10 + 0.2 * dd_score + 0.1 * wr
    return float(metrics.get("sharpe_ratio", 0.0))  # default: sharpe


# ── Backtest — single strategy ────────────────────────────────────────────────

class SimpleBacktestRequest(BaseModel):
    symbol:          str
    start_date:      str   = ""
    end_date:        str   = ""
    strategy:        str   = "ma_crossover"
    strategy_params: dict  = {}
    initial_capital: float = 10_000.0
    commission:      float = 0.001
    slippage:        float = 0.001


@app.post("/api/backtest/run")
def run_simple_backtest(req: SimpleBacktestRequest):
    sym      = req.symbol.upper().strip()
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=730)).isoformat()

    try:
        df = _bt_load_df(sym, start_dt, end_dt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch {sym}: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sym} in that range")

    defaults: dict = next((c["params"] for c in _BT_CATALOG if c["id"] == req.strategy), {})
    params   = {**defaults, **req.strategy_params}
    df_sig   = _bt_apply_strategy(df, req.strategy, params)
    equity_curve, price_series, trades = _bt_simulate(df_sig, req.initial_capital, req.commission, req.slippage)
    if not equity_curve:
        raise HTTPException(status_code=422, detail="No equity data produced")

    return {
        "symbol":          sym,
        "strategy":        req.strategy,
        "strategy_name":   next((c["name"] for c in _BT_CATALOG if c["id"] == req.strategy), req.strategy),
        "strategy_params": params,
        "metrics":         _bt_metrics(equity_curve, trades),
        "equity_curve":    equity_curve,
        "price_series":    price_series,
        "trades":          trades,
        "config":          {"initial_capital": req.initial_capital, "commission": req.commission, "slippage": req.slippage},
        "catalog":         _BT_CATALOG,
    }


# ── Backtest — compare all strategies ─────────────────────────────────────────

class BacktestCompareRequest(BaseModel):
    symbol:          str
    start_date:      str   = ""
    end_date:        str   = ""
    initial_capital: float = 10_000.0
    commission:      float = 0.001
    slippage:        float = 0.001
    rank_mode:       str   = "sharpe"


@app.post("/api/backtest/compare")
def compare_strategies(req: BacktestCompareRequest):
    sym      = req.symbol.upper().strip()
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=730)).isoformat()

    try:
        df = _bt_load_df(sym, start_dt, end_dt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch {sym}: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sym} in that range")

    results = []
    for cat in _BT_CATALOG:
        try:
            df_sig = _bt_apply_strategy(df, cat["id"], cat["params"])
            eq, _, trades = _bt_simulate(df_sig, req.initial_capital, req.commission, req.slippage)
            if not eq:
                continue
            results.append({
                "strategy":       cat["id"],
                "name":           cat["name"],
                "category":       cat["category"],
                "default_params": cat["params"],
                "metrics":        _bt_metrics(eq, trades),
                "equity_curve":   eq,
            })
        except Exception:
            logger.exception("Strategy %s failed during compare", cat["id"])

    # Buy & Hold benchmark
    start_price = float(df["Close"].iloc[0])
    bh_eq = [
        {"date": str(row["Date"])[:10],
         "portfolio_value": round(req.initial_capital * float(row["Close"]) / start_price, 2)}
        for _, row in df.iterrows()
    ]
    bh = {
        "strategy": "buy_and_hold", "name": "Buy & Hold", "category": "Benchmark",
        "default_params": {}, "metrics": _bt_metrics(bh_eq, []),
        "equity_curve": bh_eq, "rank": None,
    }

    ranked = sorted(results, key=lambda r: _rank_score(r["metrics"], req.rank_mode), reverse=True)
    for i, r in enumerate(ranked):
        r["rank"] = i + 1

    return {
        "symbol":     sym,
        "rank_mode":  req.rank_mode,
        "strategies": ranked + [bh],
        "date_range": {"start": str(df["Date"].iloc[0])[:10], "end": str(df["Date"].iloc[-1])[:10]},
    }


# ── Backtest — walk-forward ────────────────────────────────────────────────────

class WalkForwardRequest(BaseModel):
    symbol:          str
    start_date:      str   = ""
    end_date:        str   = ""
    strategy:        str   = "ma_crossover"
    strategy_params: dict  = {}
    initial_capital: float = 10_000.0
    commission:      float = 0.001
    slippage:        float = 0.001
    n_folds:         int   = 4
    train_ratio:     float = 0.6


@app.post("/api/backtest/walk-forward")
def walk_forward_backtest(req: WalkForwardRequest):
    sym      = req.symbol.upper().strip()
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=1460)).isoformat()

    try:
        df = _bt_load_df(sym, start_dt, end_dt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch {sym}: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sym}")

    defaults: dict = next((c["params"] for c in _BT_CATALOG if c["id"] == req.strategy), {})
    params   = {**defaults, **req.strategy_params}
    n_folds  = max(2, min(req.n_folds, 8))
    n        = len(df)
    fold_sz  = n // n_folds
    folds    = []

    for i in range(n_folds):
        f_start = i * fold_sz
        f_end   = (i + 1) * fold_sz if i < n_folds - 1 else n
        fold_df = df.iloc[f_start:f_end].reset_index(drop=True)
        t_end   = max(1, int(len(fold_df) * req.train_ratio))
        test_df = fold_df.iloc[t_end:].reset_index(drop=True)
        if len(test_df) < 10:
            continue
        try:
            df_sig = _bt_apply_strategy(test_df, req.strategy, params)
            eq, _, trades = _bt_simulate(df_sig, req.initial_capital, req.commission, req.slippage)
            fold_m = _bt_metrics(eq, trades) if eq else {}
        except Exception:
            eq = []
            trades = []
            fold_m = {}
        folds.append({
            "fold":         i + 1,
            "train_start":  str(fold_df["Date"].iloc[0])[:10],
            "train_end":    str(fold_df["Date"].iloc[t_end - 1])[:10],
            "test_start":   str(test_df["Date"].iloc[0])[:10] if len(test_df) else "",
            "test_end":     str(test_df["Date"].iloc[-1])[:10] if len(test_df) else "",
            "test_bars":    len(test_df),
            "num_trades":   len(trades),
            "metrics":      fold_m,
            "equity_curve": eq,
        })

    valid = [f for f in folds if f["metrics"]]
    agg: dict = {}
    if valid:
        for key in ["total_return_pct", "cagr_pct", "sharpe_ratio", "sortino_ratio",
                    "max_drawdown_pct", "win_rate_pct", "profit_factor"]:
            vals = [f["metrics"].get(key, 0.0) for f in valid]  # type: ignore[attr-defined]
            agg[f"avg_{key}"] = round(float(np.mean(vals)), 4)
            agg[f"std_{key}"] = round(float(np.std(vals)), 4)

    return {
        "symbol":            sym,
        "strategy":          req.strategy,
        "strategy_name":     next((c["name"] for c in _BT_CATALOG if c["id"] == req.strategy), req.strategy),
        "n_folds":           len(folds),
        "folds":             folds,
        "aggregate_metrics": agg,
    }


# ── Backtest — dual momentum (Gary Antonacci) ─────────────────────────────────

class DualMomentumRequest(BaseModel):
    symbol1:         str   = "SPY"
    symbol2:         str   = "EFA"
    cash_proxy:      str   = "SHY"
    lookback_months: int   = 12
    start_date:      str   = ""
    end_date:        str   = ""
    initial_capital: float = 10_000.0
    commission:      float = 0.001


@app.post("/api/backtest/dual-momentum")
def dual_momentum_backtest(req: DualMomentumRequest):
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=1825)).isoformat()
    syms     = [req.symbol1.upper(), req.symbol2.upper(), req.cash_proxy.upper()]

    dfs: dict[str, pd.Series] = {}
    for s in syms:
        raw = yf.Ticker(s).history(start=start_dt, end=end_dt, interval="1mo")
        if raw.empty:
            raise HTTPException(status_code=404, detail=f"No monthly data for {s}")
        raw = raw.reset_index()[["Date", "Close"]].dropna()
        if raw["Date"].dt.tz is not None:
            raw["Date"] = raw["Date"].dt.tz_localize(None)
        dfs[s] = raw.set_index("Date")["Close"]

    prices = pd.concat(dfs, axis=1).dropna()
    prices.columns = syms
    lb = req.lookback_months
    if len(prices) < lb + 2:
        raise HTTPException(status_code=422, detail="Not enough data for the lookback period")

    cash = req.initial_capital
    shares = 0.0
    held = syms[2]
    equity_curve: list[dict] = []
    rotation: list[dict]     = []

    for i in range(lb, len(prices)):
        row  = prices.iloc[i]
        prev = prices.iloc[i - lb]
        date_str = str(prices.index[i])[:10]
        r1 = float(row[syms[0]] / prev[syms[0]]) - 1
        r2 = float(row[syms[1]] / prev[syms[1]]) - 1
        rc = float(row[syms[2]] / prev[syms[2]]) - 1
        winner = syms[0] if r1 > r2 else syms[1]
        target = winner if (r1 if winner == syms[0] else r2) > rc else syms[2]

        if target != held:
            pv = cash + shares * float(row[held]) if shares > 0 else cash
            pv *= (1 - req.commission)
            cash   = 0.0
            shares = pv / float(row[target]) if float(row[target]) > 0 else 0.0
            held   = target

        pv = cash + shares * float(row[held])
        equity_curve.append({"date": date_str, "portfolio_value": round(pv, 2)})
        rotation.append({"date": date_str, "held": held,
                         "ret_sym1": round(r1 * 100, 2),
                         "ret_sym2": round(r2 * 100, 2),
                         "ret_cash": round(rc * 100, 2)})

    in_mkt = sum(1 for r in rotation if r["held"] != syms[2])
    return {
        "symbol1": syms[0], "symbol2": syms[1], "cash_proxy": syms[2],
        "lookback_months":    lb,
        "rotation_history":   rotation,
        "equity_curve":       equity_curve,
        "metrics":            _bt_metrics(equity_curve, []) if equity_curve else {},
        "time_in_market_pct": round(in_mkt / len(rotation) * 100, 1) if rotation else 0.0,
    }


# ── Backtest — risk parity (inverse-volatility) ───────────────────────────────

class RiskParityRequest(BaseModel):
    symbols:        list[str] = ["SPY", "TLT", "GLD", "DBC"]
    start_date:     str   = ""
    end_date:       str   = ""
    initial_capital: float = 10_000.0
    commission:     float = 0.001
    rebalance_freq: str   = "monthly"
    vol_window:     int   = 20


@app.post("/api/backtest/risk-parity")
def risk_parity_backtest(req: RiskParityRequest):
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=1825)).isoformat()
    syms     = [s.upper() for s in req.symbols[:8]]
    if len(syms) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 symbols")

    dfs: dict[str, pd.Series] = {}
    for s in syms:
        raw = yf.Ticker(s).history(start=start_dt, end=end_dt, interval="1d")
        if raw.empty:
            raise HTTPException(status_code=404, detail=f"No data for {s}")
        raw = raw.reset_index()[["Date", "Close"]].dropna()
        if raw["Date"].dt.tz is not None:
            raw["Date"] = raw["Date"].dt.tz_localize(None)
        dfs[s] = raw.set_index("Date")["Close"]

    prices  = pd.concat(dfs, axis=1).dropna()
    prices.columns = syms
    returns = prices.pct_change().dropna()
    vw      = req.vol_window
    freq_mo = 1 if req.rebalance_freq == "monthly" else 3
    cash    = req.initial_capital
    shares  = {s: 0.0 for s in syms}
    equity_curve: list[dict]    = []
    alloc_history: list[dict]   = []
    last_rebal: str | None      = None

    for i in range(vw, len(prices)):
        row      = prices.iloc[i]
        date_str = str(prices.index[i])[:10]
        pv       = sum(shares[s] * float(row[s]) for s in syms) + cash

        should_rebal = last_rebal is None
        if not should_rebal and last_rebal:
            ly, lm_mo = int(last_rebal[:4]), int(last_rebal[5:7])
            cy, cm_mo = int(date_str[:4]), int(date_str[5:7])
            should_rebal = ((cy - ly) * 12 + (cm_mo - lm_mo)) >= freq_mo

        if should_rebal:
            recent = returns.iloc[max(0, i - vw):i]
            vols   = recent.std() + 1e-9
            inv_v  = 1.0 / vols
            w      = (inv_v / inv_v.sum()).to_dict()
            if last_rebal is not None:
                pv *= (1 - req.commission)
            for s in syms:
                shares[s] = pv * w[s] / float(row[s]) if float(row[s]) > 0 else 0.0
            cash = 0.0
            last_rebal = date_str
            alloc_history.append({"date": date_str, **{s: round(w[s], 4) for s in syms}})

        pv = sum(shares[s] * float(row[s]) for s in syms) + cash
        equity_curve.append({"date": date_str, "portfolio_value": round(pv, 2)})

    return {
        "symbols":            syms,
        "equity_curve":       equity_curve,
        "metrics":            _bt_metrics(equity_curve, []) if equity_curve else {},
        "allocation_history": alloc_history,
        "rebalance_freq":     req.rebalance_freq,
    }


# ── Portfolio Research ────────────────────────────────────────────────────────


def _pt_load_prices(
    symbols: list[str], start_dt: str, end_dt: str
) -> tuple[pd.DataFrame, list[str]]:
    """Load and align daily close prices. Returns (prices_df, failed_symbols)."""
    series: dict[str, pd.Series] = {}
    failed: list[str] = []
    for sym in symbols:
        try:
            raw = yf.Ticker(sym).history(start=start_dt, end=end_dt, interval="1d")
            if raw.empty:
                failed.append(sym)
                continue
            raw = raw.reset_index()[["Date", "Close"]].dropna()
            if raw["Date"].dt.tz is not None:
                raw["Date"] = raw["Date"].dt.tz_localize(None)
            s = raw.set_index("Date")["Close"].rename(sym)
            if len(s) < 20:
                failed.append(sym)
                continue
            series[sym] = s
        except Exception:
            failed.append(sym)
    if not series:
        return pd.DataFrame(), failed
    prices = pd.concat(series.values(), axis=1)
    prices.columns = list(series.keys())
    prices = prices.sort_index()
    prices = prices.ffill(limit=5)
    # Drop symbols with >40% missing after forward-fill
    good = [c for c in prices.columns if prices[c].notna().mean() >= 0.6]
    dropped = [c for c in prices.columns if c not in good]
    failed += dropped
    prices = prices[good]
    return prices, failed


def _pt_rebal_idx(index: pd.DatetimeIndex, freq: str) -> list[int]:
    """Return 0-based integer positions where a new rebalancing period starts."""
    positions: list[int] = []
    last_mo, last_qtr = -1, -1
    for i, dt in enumerate(index):
        mo  = dt.month
        qtr = (mo - 1) // 3
        if freq == "monthly" and mo != last_mo:
            positions.append(i)
            last_mo = mo
        elif freq == "quarterly" and qtr != last_qtr:
            positions.append(i)
            last_qtr = qtr
    return positions


def _pw_equal_weight(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    syms = [c for c in window.columns if window[c].notna().any()]
    n = len(syms)
    return {s: 1.0 / n for s in syms} if n else {}


def _pw_momentum_rotation(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    top_n     = int(cfg.get("top_n", 3))
    risk_off  = bool(cfg.get("risk_off", False))
    defensive = str(cfg.get("defensive", "")).upper() or None

    syms = [c for c in window.columns if window[c].notna().any()]
    if len(window) < 2:
        return _pw_equal_weight(window, cfg)

    first = window.ffill().bfill().iloc[0]
    last  = window.ffill().bfill().iloc[-1]
    ret   = {s: float(last[s] / first[s]) - 1.0 if first[s] > 0 else -1.0 for s in syms}

    rank_pool = [s for s in syms if s != defensive]
    ranked    = sorted(rank_pool, key=lambda s: ret.get(s, -999), reverse=True)
    selected  = ranked[:top_n]

    if risk_off:
        selected = [s for s in selected if ret.get(s, -1) > 0]
        if not selected:
            selected = [defensive] if (defensive and defensive in syms) else []

    if not selected:
        return {s: 0.0 for s in syms}

    n = len(selected)
    return {s: 1.0 / n if s in selected else 0.0 for s in syms}


def _pw_dual_momentum(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    top_n     = int(cfg.get("top_n", 1))
    defensive = str(cfg.get("defensive", "TLT")).upper()

    syms = [c for c in window.columns if window[c].notna().any()]
    if len(window) < 2:
        return {s: 1.0 / len(syms) for s in syms}

    first = window.ffill().bfill().iloc[0]
    last  = window.ffill().bfill().iloc[-1]
    ret   = {s: float(last[s] / first[s]) - 1.0 if first[s] > 0 else -1.0 for s in syms}

    # Relative momentum: rank non-defensive assets
    rank_pool = [s for s in syms if s != defensive]
    ranked    = sorted(rank_pool, key=lambda s: ret.get(s, -999), reverse=True)
    selected  = ranked[:top_n]

    # Absolute momentum: only keep assets with positive return
    selected  = [s for s in selected if ret.get(s, -1) > 0]

    if not selected:
        if defensive in syms:
            return {s: 1.0 if s == defensive else 0.0 for s in syms}
        return {s: 0.0 for s in syms}

    n = len(selected)
    return {s: 1.0 / n if s in selected else 0.0 for s in syms}


def _pw_risk_parity(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    max_wt = float(cfg.get("max_weight", 0.5))
    min_wt = float(cfg.get("min_weight", 0.02))

    syms = [c for c in window.columns if window[c].notna().any()]
    n    = len(syms)
    if n == 0:
        return {}
    if len(window) < 5:
        return {s: 1.0 / n for s in syms}

    rets = window[syms].pct_change().dropna()
    vols = rets.std() + 1e-9
    inv_v = 1.0 / vols
    w_arr = (inv_v / inv_v.sum()).values.copy()

    # Iterative constraint projection: clip → renormalise → repeat until stable
    for _ in range(20):
        w_arr = np.clip(w_arr, min_wt, max_wt)
        total = w_arr.sum()
        if total < 1e-12:
            w_arr = np.full(n, 1.0 / n)
            break
        w_arr /= total
        if np.all(w_arr >= min_wt - 1e-9) and np.all(w_arr <= max_wt + 1e-9):
            break

    return {s: float(w) for s, w in zip(syms, w_arr, strict=False)}


def _pt_simulate(
    prices: pd.DataFrame,
    weight_fn,
    cfg: dict,
) -> dict:
    """Core portfolio simulation: equity curve, allocation history, rebalance log, turnover."""
    syms       = list(prices.columns)
    ic         = float(cfg.get("initial_capital", 10_000.0))
    commission = float(cfg.get("commission", 0.001))
    freq       = str(cfg.get("rebalance_freq", "monthly"))
    lookback   = int(cfg.get("lookback_months", 6)) * 21   # convert months → trading days
    vol_target = float(cfg.get("vol_target_pct", 0.0)) / 100.0

    rebal_positions = set(_pt_rebal_idx(prices.index, freq))

    shares: dict[str, float] = {s: 0.0 for s in syms}
    cash            = ic
    equity_curve: list[dict]  = []
    alloc_history: list[dict] = []
    rebal_log: list[dict]     = []
    exposure_history: list[dict] = []
    prev_weights: dict[str, float] = {s: 0.0 for s in syms}
    total_turnover  = 0.0
    n_rebal         = 0
    days_invested   = 0
    total_exposure  = 0.0

    for i, (dt, row) in enumerate(prices.iterrows()):
        date_str = str(dt)[:10]
        pv = cash + sum(
            shares[s] * float(row[s])
            for s in syms if not pd.isna(row.get(s, float("nan")))
        )

        if i in rebal_positions and i > 0:
            win_start = max(0, i - lookback)
            window    = prices.iloc[win_start:i]

            raw_weights = weight_fn(window, cfg)

            # Volatility targeting overlay
            exposure = 1.0
            if vol_target > 0 and len(window) >= 20:
                rets = window.pct_change().dropna()
                if not rets.empty and len(raw_weights) > 0:
                    w_arr = np.array([raw_weights.get(s, 0.0) for s in syms])
                    if w_arr.sum() > 1e-9:
                        port_rets = rets[syms].fillna(0) @ w_arr
                        realised_vol = float(port_rets.std() * math.sqrt(252))
                        if realised_vol > 1e-6:
                            exposure = min(1.0, vol_target / realised_vol)
                            raw_weights = {s: w * exposure for s, w in raw_weights.items()}

            # Turnover
            turnover = sum(
                abs(raw_weights.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in syms
            ) / 2.0
            total_turnover += turnover
            n_rebal += 1

            # Apply commission on rebalance
            pv *= (1 - commission)
            for s in syms:
                p = float(row.get(s, 0.0) or 0.0)
                shares[s] = pv * raw_weights.get(s, 0.0) / p if p > 0 else 0.0
            cash = 0.0
            prev_weights = dict(raw_weights)

            alloc_history.append({
                "date": date_str,
                **{s: round(raw_weights.get(s, 0.0), 4) for s in syms},
            })
            rebal_log.append({
                "date": date_str,
                "weights": {s: round(raw_weights.get(s, 0.0), 4) for s in syms},
                "turnover_pct": round(turnover * 100, 1),
            })
            if vol_target > 0:
                exposure_history.append({"date": date_str, "exposure": round(exposure, 3)})

        invested = any(shares[s] > 0 for s in syms)
        if invested:
            days_invested += 1

        pv = cash + sum(
            shares[s] * float(row[s])
            for s in syms if not pd.isna(row.get(s, float("nan")))
        )
        equity_curve.append({"date": date_str, "portfolio_value": round(pv, 2)})

        if vol_target > 0:
            total_exposure += prev_weights and sum(prev_weights.values()) or 0.0

    avg_turnover_per_rebal = (total_turnover / n_rebal * 100) if n_rebal > 0 else 0.0
    time_in_mkt = (days_invested / len(equity_curve) * 100) if equity_curve else 0.0

    return {
        "equity_curve":       equity_curve,
        "alloc_history":      alloc_history,
        "rebal_log":          rebal_log,
        "exposure_history":   exposure_history,
        "valid_symbols":      syms,
        "n_rebalances":       n_rebal,
        "turnover_pct":       round(avg_turnover_per_rebal, 1),
        "time_in_market_pct": round(time_in_mkt, 1),
    }


class PortfolioBacktestRequest(BaseModel):
    universe:        list[str] = ["SPY", "QQQ", "TLT", "GLD", "AAPL", "MSFT", "NVDA"]
    strategy:        str   = "momentum_rotation"
    start_date:      str   = ""
    end_date:        str   = ""
    initial_capital: float = 10_000.0
    commission:      float = 0.001
    rebalance_freq:  str   = "monthly"
    lookback_months: int   = 6
    top_n:           int   = 3
    risk_off:        bool  = False
    defensive:       str   = "TLT"
    vol_target_pct:  float = 0.0
    max_weight:      float = 0.5
    min_weight:      float = 0.02
    benchmark:       str   = "SPY"


_PT_STRATEGY_FNS: dict[str, object] = {
    "equal_weight":       _pw_equal_weight,
    "momentum_rotation":  _pw_momentum_rotation,
    "dual_momentum":      _pw_dual_momentum,
    "risk_parity":        _pw_risk_parity,
}


@app.post("/api/portfolio/backtest")
def portfolio_backtest(req: PortfolioBacktestRequest):
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=1825)).isoformat()

    syms = [s.upper().strip() for s in req.universe[:20] if s.strip()]
    bm   = req.benchmark.upper().strip()
    if bm not in syms:
        syms_with_bm = syms + [bm]
    else:
        syms_with_bm = syms

    if len(syms) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 symbols in universe")

    strat_fn = _PT_STRATEGY_FNS.get(req.strategy)
    if strat_fn is None:
        raise HTTPException(status_code=400, detail=f"Unknown strategy: {req.strategy}")

    prices, failed = _pt_load_prices(syms_with_bm, start_dt, end_dt)
    if prices.empty:
        raise HTTPException(status_code=404, detail="No price data found for any symbol")

    # Separate benchmark series, keep only universe symbols
    bm_series  = prices[bm] if bm in prices.columns else None
    port_syms  = [s for s in syms if s in prices.columns]
    if len(port_syms) < 2:
        raise HTTPException(status_code=422, detail="Fewer than 2 symbols had sufficient data")

    port_prices = prices[port_syms].dropna(how="all")

    cfg = {
        "initial_capital": req.initial_capital,
        "commission":      req.commission,
        "rebalance_freq":  req.rebalance_freq,
        "lookback_months": req.lookback_months,
        "top_n":           req.top_n,
        "risk_off":        req.risk_off,
        "defensive":       req.defensive.upper(),
        "vol_target_pct":  req.vol_target_pct,
        "max_weight":      req.max_weight,
        "min_weight":      req.min_weight,
    }

    sim = _pt_simulate(port_prices, strat_fn, cfg)

    # Benchmark buy-and-hold
    bm_equity: list[dict] = []
    if bm_series is not None:
        bm_prices = bm_series.loc[port_prices.index].dropna()
        start_p   = float(bm_prices.iloc[0]) if not bm_prices.empty else 1.0
        bm_equity = [
            {"date": str(dt)[:10], "portfolio_value": round(req.initial_capital * float(p) / start_p, 2)}
            for dt, p in bm_prices.items()
        ]

    port_metrics = _bt_metrics(sim["equity_curve"], [])
    bm_metrics   = _bt_metrics(bm_equity, []) if bm_equity else {}

    return {
        "strategy":           req.strategy,
        "universe":           syms,
        "valid_symbols":      sim["valid_symbols"],
        "failed_symbols":     failed,
        "benchmark":          bm,
        "date_range":         {
            "start": str(port_prices.index[0])[:10] if not port_prices.empty else start_dt,
            "end":   str(port_prices.index[-1])[:10] if not port_prices.empty else end_dt,
        },
        "rebalance_freq":     req.rebalance_freq,
        "n_rebalances":       sim["n_rebalances"],
        "turnover_pct":       sim["turnover_pct"],
        "time_in_market_pct": sim["time_in_market_pct"],
        "metrics":            port_metrics,
        "equity_curve":       sim["equity_curve"],
        "benchmark_metrics":  bm_metrics,
        "benchmark_equity":   bm_equity,
        "alloc_history":      sim["alloc_history"],
        "rebal_log":          sim["rebal_log"],
        "exposure_history":   sim["exposure_history"],
        "config":             cfg,
    }


# ── Monte Carlo ────────────────────────────────────────────────────────────────


class MonteCarloRequest(BaseModel):
    symbol:          str
    strategy:        str   = "ma_crossover"
    strategy_params: dict  = {}
    start_date:      str   = ""
    end_date:        str   = ""
    initial_capital: float = 10_000.0
    commission:      float = 0.001
    slippage:        float = 0.001
    n_simulations:   int   = 1_000
    stop_loss_pct:   float = 0.0
    take_profit_pct: float = 0.0


@app.post("/api/backtest/monte-carlo")
def monte_carlo_backtest(req: MonteCarloRequest):
    sym    = req.symbol.upper().strip()
    end_dt = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=1825)).isoformat()

    try:
        df = _bt_load_df(sym, start_dt, end_dt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Data error for {sym}: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sym}")

    cat = next((c for c in _BT_CATALOG if c["id"] == req.strategy), None)
    params = {**(cat["params"] if cat else {}), **req.strategy_params}
    try:
        df_sig = _bt_apply_strategy(df, req.strategy, params)
        equity, _, trades = _bt_simulate(
            df_sig, req.initial_capital, req.commission, req.slippage,
            req.stop_loss_pct, req.take_profit_pct,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Strategy error: {exc}") from exc

    if len(equity) < 20:
        raise HTTPException(status_code=422, detail="Insufficient equity curve data")

    # Extract daily returns for bootstrap
    vals    = np.array([e["portfolio_value"] for e in equity], dtype=float)
    dr      = np.diff(vals) / np.maximum(vals[:-1], 1e-9)
    n_days  = len(dr)
    n_sims  = min(max(100, req.n_simulations), 10_000)
    ic      = req.initial_capital
    rng     = np.random.default_rng(42)

    # Bootstrap: sample daily returns with replacement
    samples     = rng.choice(dr, size=(n_sims, n_days), replace=True)
    paths       = np.empty((n_sims, n_days + 1))
    paths[:, 0] = ic
    paths[:, 1:] = ic * np.cumprod(1 + samples, axis=1)
    paths       = np.maximum(paths, 0.0)

    terminal = paths[:, -1]

    # Max drawdown per path
    peak      = np.maximum.accumulate(paths, axis=1)
    dd        = np.where(peak > 0, (paths - peak) / peak, 0.0)
    max_dd_pp = np.abs(dd.min(axis=1))

    # Buy & Hold final
    bh_final = ic * float(df["Close"].iloc[-1]) / float(df["Close"].iloc[0])

    # Percentile paths for visualisation (thinned to ≤ 100 points)
    pct_levels = [5, 25, 50, 75, 95]
    pct_terminals = np.percentile(terminal, pct_levels)
    step = max(1, n_days // 100)
    path_pcts: dict[str, list[float]] = {}
    for level, target in zip(pct_levels, pct_terminals, strict=False):
        idx = int(np.argmin(np.abs(terminal - target)))
        path_pcts[f"p{level}"] = [round(v, 2) for v in paths[idx, ::step].tolist()]

    worst5_mask = terminal <= np.percentile(terminal, 5)
    es = float(terminal[worst5_mask].mean())

    return {
        "symbol":          sym,
        "strategy":        req.strategy,
        "n_simulations":   n_sims,
        "n_days":          n_days,
        "initial_capital": ic,
        "terminal_wealth": {
            "p5":                  round(float(np.percentile(terminal, 5)),  2),
            "p25":                 round(float(np.percentile(terminal, 25)), 2),
            "p50":                 round(float(np.percentile(terminal, 50)), 2),
            "p75":                 round(float(np.percentile(terminal, 75)), 2),
            "p95":                 round(float(np.percentile(terminal, 95)), 2),
            "prob_profit_pct":     round(float((terminal > ic).mean()) * 100, 1),
            "prob_beats_bh_pct":   round(float((terminal > bh_final).mean()) * 100, 1),
            "expected_shortfall":  round(es, 2),
        },
        "drawdown": {
            "median_max_dd_pct":  round(float(np.median(max_dd_pp))         * 100, 2),
            "p95_max_dd_pct":     round(float(np.percentile(max_dd_pp, 95)) * 100, 2),
            "prob_dd_gt_15_pct":  round(float((max_dd_pp > 0.15).mean())    * 100, 1),
            "prob_dd_gt_25_pct":  round(float((max_dd_pp > 0.25).mean())    * 100, 1),
        },
        "path_percentiles": path_pcts,
        "buy_and_hold_final": round(bh_final, 2),
    }


# ── Auto Strategy Analyzer ────────────────────────────────────────────────────

_BT_PARAM_GRIDS: dict[str, list[dict]] = {
    "ma_crossover": [
        {"short_window": sw, "long_window": lw}
        for sw in [5, 10, 20, 50]
        for lw in [50, 100, 150, 200]
        if sw < lw
    ],
    "rsi_mean_reversion": [
        {"rsi_period": p, "oversold": ov, "overbought": ob}
        for p in [2, 7, 14]
        for ov in [5, 10, 20, 30]
        for ob in [50, 60, 70]
        if ov < ob
    ],
    "bollinger_bands": [
        {"window": w, "num_std": s}
        for w in [10, 20, 50]
        for s in [1.5, 2.0, 2.5]
    ],
    "momentum": [
        {"lookback_days": lb}
        for lb in [20, 60, 120, 252]
    ],
    "turtle_trading": [
        {"entry_period": ep, "exit_period": xp}
        for ep in [10, 20, 40]
        for xp in [5, 10, 20]
        if xp < ep
    ],
    "donchian_channel": [{"period": p} for p in [10, 20, 40]],
    "supertrend": [
        {"atr_period": p, "multiplier": m}
        for p in [7, 10, 14]
        for m in [2.0, 3.0, 4.0]
    ],
    "connors_rsi": [
        {"rsi3_period": 3, "streak_period": 2, "rank_period": rp, "oversold": ov, "overbought": ob}
        for rp in [50, 100]
        for ov in [10, 20]
        for ob in [60, 70]
    ],
    "vwap_reversion": [
        {"vwap_period": p, "band_mult": m}
        for p in [10, 20]
        for m in [1.0, 1.5, 2.0]
    ],
    "atr_breakout": [
        {"atr_period": p, "breakout_mult": m}
        for p in [10, 14]
        for m in [1.0, 1.5, 2.0]
    ],
}


def _wf_optimize(
    df: pd.DataFrame,
    strategy_id: str,
    param_grid: list[dict],
    initial_capital: float,
    commission: float,
    slippage: float,
    n_folds: int = 3,
    train_ratio: float = 0.6,
    stop_loss_pct: float = 0.0,
    take_profit_pct: float = 0.0,
) -> dict | None:
    """Walk-forward parameter optimisation. Returns OOS metrics and recommended params."""
    n = len(df)
    fold_size = n // n_folds
    oos_results: list[dict] = []
    best_params_per_fold: list[dict] = []

    for i in range(n_folds):
        f_start  = i * fold_size
        f_end    = (i + 1) * fold_size if i < n_folds - 1 else n
        fold_df  = df.iloc[f_start:f_end].reset_index(drop=True)
        t_end    = max(30, int(len(fold_df) * train_ratio))
        train_df = fold_df.iloc[:t_end].reset_index(drop=True)
        test_df  = fold_df.iloc[t_end:].reset_index(drop=True)
        if len(train_df) < 30 or len(test_df) < 10:
            continue

        best_is_sharpe = -1e9
        best_params    = param_grid[0]
        for params in param_grid:
            try:
                df_sig = _bt_apply_strategy(train_df, strategy_id, params)
                eq, _, trades = _bt_simulate(df_sig, initial_capital, commission, slippage, stop_loss_pct, take_profit_pct)
                if len(eq) < 5:
                    continue
                m = _bt_metrics(eq, trades)
                if m["sharpe_ratio"] > best_is_sharpe:
                    best_is_sharpe = m["sharpe_ratio"]
                    best_params    = params
            except Exception:
                continue

        try:
            df_sig = _bt_apply_strategy(test_df, strategy_id, best_params)
            eq, _, trades = _bt_simulate(df_sig, initial_capital, commission, slippage, stop_loss_pct, take_profit_pct)
            if len(eq) < 5:
                continue
            oos_results.append(_bt_metrics(eq, trades))
            best_params_per_fold.append(best_params)
        except Exception:
            continue

    if not oos_results:
        return None

    agg: dict = {}
    for key in oos_results[0]:
        vals = [r[key] for r in oos_results if isinstance(r.get(key), (int, float))]
        if vals:
            agg[key] = round(float(np.mean(vals)), 4)

    best_fold = max(range(len(oos_results)), key=lambda i: oos_results[i].get("sharpe_ratio", -1e9))
    all_same  = all(p == best_params_per_fold[0] for p in best_params_per_fold)

    return {
        "oos_metrics":        agg,
        "recommended_params": best_params_per_fold[best_fold],
        "n_folds_evaluated":  len(oos_results),
        "param_consistency":  1.0 if all_same else round(1.0 - 0.3 * (len(set(str(p) for p in best_params_per_fold)) - 1) / max(len(best_params_per_fold) - 1, 1), 3),
        "fold_sharpes":       [round(r.get("sharpe_ratio", 0), 3) for r in oos_results],
    }


def _compute_weighted_scores(results: list[dict]) -> list[float]:
    """Normalise OOS metrics and compute weighted composite scores."""
    def _norm(vals: list[float]) -> list[float]:
        mn, mx = min(vals), max(vals)
        rng    = mx - mn
        return [(v - mn) / rng if rng > 1e-9 else 0.5 for v in vals]

    def _get(r: dict, k: str) -> float:
        return float(r.get("oos_metrics", {}).get(k, 0.0))

    sharpes = [_get(r, "sharpe_ratio")    for r in results]
    cagrs   = [_get(r, "cagr_pct")        for r in results]
    dds     = [_get(r, "max_drawdown_pct") for r in results]
    pfs     = [_get(r, "profit_factor")   for r in results]
    wrs     = [_get(r, "win_rate_pct")    for r in results]
    nts     = [_get(r, "num_trades")      for r in results]

    sharpe_n = _norm(sharpes)
    cagr_n   = _norm(cagrs)
    dd_n     = _norm([-d for d in dds])
    pf_n     = _norm(pfs)
    rel_raw  = [wr / 100 * min(1.0, nt / 20.0) for wr, nt in zip(wrs, nts, strict=False)]
    rel_n    = _norm(rel_raw)

    return [
        round(0.35 * sh + 0.25 * ca + 0.20 * dd + 0.10 * pf + 0.10 * re, 4)
        for sh, ca, dd, pf, re in zip(sharpe_n, cagr_n, dd_n, pf_n, rel_n, strict=False)
    ]


def _stability_analysis(
    df: pd.DataFrame,
    strategy_id: str,
    best_params: dict,
    initial_capital: float,
    commission: float,
    slippage: float,
) -> dict:
    try:
        df_sig = _bt_apply_strategy(df, strategy_id, best_params)
        eq, _, trades = _bt_simulate(df_sig, initial_capital, commission, slippage)
    except Exception:
        return {}
    if len(eq) < 10:
        return {}

    values = np.array([e["portfolio_value"] for e in eq], dtype=float)
    dates  = [e["date"] for e in eq]

    # Yearly performance
    yearly: dict[str, list[float]] = {}
    for e in eq:
        yearly.setdefault(e["date"][:4], []).append(e["portfolio_value"])
    yearly_perf = [
        {"year": yr, "return_pct": round((v[-1] - v[0]) / v[0] * 100, 2)}
        for yr, v in sorted(yearly.items()) if len(v) >= 2
    ]

    # Rolling 63-day Sharpe
    dr  = np.diff(values) / np.maximum(values[:-1], 1e-9)
    win = min(63, len(dr) - 1)
    rolling_sharpe: list[dict] = []
    if win > 1:
        for i in range(win, len(dr)):
            wd = dr[i - win:i]
            s  = float(wd.mean() / wd.std() * math.sqrt(252)) if wd.std() > 1e-9 else 0.0
            rolling_sharpe.append({"date": dates[i + 1], "value": round(s, 3)})

    # Market regime analysis (MA200 bull/bear, vol high/low)
    close = df["Close"].values
    ma200 = pd.Series(close).rolling(200, min_periods=1).mean().values
    ret_a = np.diff(close) / np.maximum(close[:-1], 1e-9)
    vol_a = pd.Series(ret_a).rolling(20, min_periods=1).std().values
    med_v = float(np.median(vol_a[~np.isnan(vol_a)])) if len(vol_a) > 0 else 0.0

    df_dates = [str(d)[:10] for d in df["Date"].values]
    d2i      = {d: i for i, d in enumerate(df_dates)}
    regime_rets: dict[str, list[float]] = {"bull": [], "bear": [], "hv": [], "lv": []}
    prev_pv = initial_capital

    for e in eq:
        idx = d2i.get(e["date"])
        if idx is None or idx == 0:
            prev_pv = e["portfolio_value"]
            continue
        day_ret = (e["portfolio_value"] - prev_pv) / max(prev_pv, 1e-9)
        regime_rets["bull" if close[idx] > ma200[idx] else "bear"].append(day_ret)
        vi = min(idx - 1, len(vol_a) - 1)
        regime_rets["hv" if vol_a[vi] > med_v else "lv"].append(day_ret)
        prev_pv = e["portfolio_value"]

    def _cum(rets: list[float]) -> float:
        r = 1.0
        for x in rets:
            r *= (1 + x)
        return round((r - 1) * 100, 2)

    n = max(len(eq), 1)
    regime_perf = {
        "bull_return_pct":     _cum(regime_rets["bull"]),
        "bear_return_pct":     _cum(regime_rets["bear"]),
        "high_vol_return_pct": _cum(regime_rets["hv"]),
        "low_vol_return_pct":  _cum(regime_rets["lv"]),
        "time_in_bull_pct":    round(len(regime_rets["bull"]) / n * 100, 1),
        "time_in_bear_pct":    round(len(regime_rets["bear"]) / n * 100, 1),
    }

    avg_hold = 0.0
    if trades:
        try:
            from datetime import datetime as _dt
            avg_hold = float(np.mean([
                (_dt.fromisoformat(t["exit_date"]) - _dt.fromisoformat(t["entry_date"])).days
                for t in trades
            ]))
        except Exception:
            pass

    return {
        "yearly_performance": yearly_perf,
        "rolling_sharpe":     rolling_sharpe[-120:],
        "regime_performance": regime_perf,
        "num_trades":         len(trades),
        "avg_holding_days":   round(avg_hold, 1),
    }


def _robustness_check(
    df: pd.DataFrame,
    strategy_id: str,
    best_params: dict,
    initial_capital: float,
    commission: float,
    slippage: float,
) -> dict:
    def _run(params: dict, comm: float, slip: float, label: str) -> dict | None:
        try:
            df_sig = _bt_apply_strategy(df, strategy_id, params)
            eq, _, trades = _bt_simulate(df_sig, initial_capital, comm, slip)
            if not eq:
                return None
            m = _bt_metrics(eq, trades)
            return {"test": label, "sharpe": m["sharpe_ratio"],
                    "cagr_pct": m["cagr_pct"], "max_drawdown_pct": m["max_drawdown_pct"]}
        except Exception:
            return None

    baseline   = _run(best_params, commission, slippage, "Baseline")
    variations: list[dict] = []

    # Parameter ±20%
    for key, val in best_params.items():
        if isinstance(val, (int, float)) and val > 0:
            for mult, tag in [(0.8, "-20%"), (1.2, "+20%")]:
                new_val = max(1, int(val * mult)) if isinstance(val, int) else round(val * mult, 2)
                r = _run({**best_params, key: new_val}, commission, slippage, f"{key} {tag}")
                if r:
                    variations.append(r)

    # Transaction cost stress
    for mult in [2, 5, 10]:
        r = _run(best_params, commission * mult, slippage, f"Commission ×{mult}")
        if r:
            variations.append(r)

    # Slippage stress
    for mult in [3, 10]:
        r = _run(best_params, commission, slippage * mult, f"Slippage ×{mult}")
        if r:
            variations.append(r)

    # Start/end date sensitivity (±10% of bars)
    trim = max(10, len(df) // 10)
    for label, sub in [("Start +10%", df.iloc[trim:].reset_index(drop=True)),
                        ("End -10%",   df.iloc[:-trim].reset_index(drop=True))]:
        r = _run(best_params, commission, slippage, label) if len(sub) >= 30 else None
        if r:
            variations.append(r)

    # Stability score: fraction of tests where Sharpe > 0 and within 50% of baseline
    stability = 0.0
    if baseline and variations:
        bs = baseline["sharpe"]
        n_ok = sum(
            1 for v in variations
            if v["sharpe"] > 0 and (bs == 0 or abs(v["sharpe"] - bs) / (abs(bs) + 1e-9) < 0.5)
        )
        stability = round(n_ok / len(variations), 3)

    return {"baseline": baseline, "variations": variations, "stability_score": stability}


def _generate_narrative(winner: dict, bh_metrics: dict) -> dict:
    m    = winner.get("oos_metrics", {})
    rob  = winner.get("robustness", {})
    stab = winner.get("stability", {})

    oos_sharpe  = float(m.get("sharpe_ratio", 0))
    robustness  = float(rob.get("stability_score", 0.5))
    n_folds     = int(winner.get("n_folds_evaluated", 0))
    param_con   = float(winner.get("param_consistency", 1.0))

    beats_ret    = float(m.get("total_return_pct", 0)) > float(bh_metrics.get("total_return_pct", 0))
    beats_sharpe = oos_sharpe > float(bh_metrics.get("sharpe_ratio", 0))
    reduces_dd   = float(m.get("max_drawdown_pct", -100)) > float(bh_metrics.get("max_drawdown_pct", -100))

    if oos_sharpe > 0.8 and n_folds >= 2 and robustness > 0.7:
        confidence = "High"
    elif oos_sharpe > 0.3 and n_folds >= 2:
        confidence = "Medium"
    else:
        confidence = "Low"

    # Reason
    parts: list[str] = []
    if beats_sharpe:
        parts.append(f"best out-of-sample Sharpe ratio ({oos_sharpe:.2f} vs Buy & Hold {bh_metrics.get('sharpe_ratio', 0):.2f})")
    else:
        parts.append(f"best composite risk-adjusted score across {n_folds} out-of-sample test fold(s)")
    if reduces_dd:
        parts.append(f"reduced max drawdown to {m.get('max_drawdown_pct', 0):.1f}% vs Buy & Hold {bh_metrics.get('max_drawdown_pct', 0):.1f}%")
    reason = "Selected because it achieved the " + " and ".join(parts) + "."

    # Regime-based strengths / weaknesses
    regime      = stab.get("regime_performance", {}) if stab else {}
    bull_r      = float(regime.get("bull_return_pct", 0))
    bear_r      = float(regime.get("bear_return_pct", 0))
    hv_r        = float(regime.get("high_vol_return_pct", 0))
    lv_r        = float(regime.get("low_vol_return_pct", 0))
    performs_well: list[str] = []
    fails_in: list[str]      = []

    if bull_r > 0 and bull_r > bear_r:
        performs_well.append("Bull markets (price above MA200)")
    if bear_r > 0 and bear_r >= bull_r:
        performs_well.append("Bear markets and defensive periods")
    if hv_r > lv_r and hv_r > 0:
        performs_well.append("High-volatility environments")
    if lv_r > hv_r and lv_r > 0:
        performs_well.append("Low-volatility trending markets")
    if float(m.get("win_rate_pct", 0)) > 55:
        performs_well.append("Consistent positive expectancy")

    if bull_r < 0 and not any("Bull" in p for p in performs_well):
        fails_in.append("Strong trending bull markets (too much time in cash)")
    if hv_r < -5:
        fails_in.append("High-volatility periods (whipsaw risk)")
    if float(m.get("num_trades", 0)) < 5:
        fails_in.append("Low trade count — statistical significance is limited")
    if float(m.get("profit_factor", 0)) < 1.2 and float(m.get("num_trades", 0)) > 0:
        fails_in.append("Low profit factor — wins barely exceed losses")

    # Warnings
    warnings: list[str] = []
    if not beats_ret:
        warnings.append(f"Absolute return ({m.get('total_return_pct', 0):.1f}%) trails Buy & Hold ({bh_metrics.get('total_return_pct', 0):.1f}%)")
    if not beats_sharpe:
        warnings.append("Does not outperform Buy & Hold on a risk-adjusted basis")
    if float(m.get("num_trades", 0)) < 10:
        warnings.append(f"Low trade count ({int(m.get('num_trades', 0))}) — results may not be statistically reliable")
    if robustness < 0.5:
        warnings.append("Poor robustness: Sharpe degrades significantly under cost stress or parameter change")
    if param_con < 0.7:
        warnings.append("Inconsistent optimal parameters across folds — possible overfitting signal")

    # Key risks
    key_risks: list[str] = []
    if float(m.get("max_drawdown_pct", 0)) < -25:
        key_risks.append(f"Significant drawdown risk: {m.get('max_drawdown_pct', 0):.1f}% max drawdown")
    if float(m.get("num_trades", 0)) > 80:
        key_risks.append("High turnover — performance may erode with realistic transaction costs")
    if confidence == "Low":
        key_risks.append("Low confidence rating: do not deploy without extended out-of-sample validation")

    if confidence == "High" and beats_sharpe:
        next_action = "Paper trade for 3–6 months to confirm live performance, then size positions conservatively (≤1% risk per trade)."
    elif confidence == "Medium":
        next_action = "Extend the test period and validate on at least 2 additional symbols before deploying capital."
    else:
        next_action = "Do not deploy. Consider a passive Buy & Hold approach or continue researching alternative strategies."

    return {
        "confidence":                       confidence,
        "beats_buy_and_hold_return":        beats_ret,
        "beats_buy_and_hold_risk_adjusted": beats_sharpe,
        "reduces_max_drawdown":             reduces_dd,
        "reason":                           reason,
        "performs_well_in":                 performs_well or ["Insufficient data to determine"],
        "fails_in":                         fails_in     or ["Insufficient data to determine"],
        "warnings":                         warnings,
        "key_risks":                        key_risks,
        "next_action":                      next_action,
    }


class AutoAnalyzeRequest(BaseModel):
    symbol:          str
    start_date:      str   = ""
    end_date:        str   = ""
    initial_capital: float = 10_000.0
    commission:      float = 0.001
    slippage:        float = 0.001
    n_folds:         int   = 3
    train_ratio:     float = 0.6
    stop_loss_pct:   float = 0.0
    take_profit_pct: float = 0.0


@app.post("/api/backtest/auto-analyze")
def auto_analyze(req: AutoAnalyzeRequest):
    sym      = req.symbol.upper().strip()
    end_dt   = req.end_date   or today_syd().isoformat()
    start_dt = req.start_date or (today_syd() - timedelta(days=1460)).isoformat()

    try:
        df = _bt_load_df(sym, start_dt, end_dt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch {sym}: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sym}")

    ic, comm, slip = req.initial_capital, req.commission, req.slippage

    # 1. Walk-forward optimise each strategy
    strategy_results: list[dict] = []
    for cat in _BT_CATALOG:
        sid  = cat["id"]
        grid = _BT_PARAM_GRIDS.get(sid, [cat["params"]])
        res  = _wf_optimize(df, sid, grid, ic, comm, slip,
                            req.n_folds, req.train_ratio, req.stop_loss_pct, req.take_profit_pct)
        if res is None:
            continue
        # Full-period run with best params (for equity curve and reference metrics)
        try:
            df_sig = _bt_apply_strategy(df, sid, res["recommended_params"])
            f_eq, _, f_trades = _bt_simulate(df_sig, ic, comm, slip, req.stop_loss_pct, req.take_profit_pct)
            full_m = _bt_metrics(f_eq, f_trades) if f_eq else {}
        except Exception:
            f_eq = []
            full_m = {}

        strategy_results.append({
            "strategy_id":       sid,
            "strategy_name":     cat["name"],
            "category":          cat["category"],
            "n_combos_tested":   len(grid),
            "n_folds_evaluated": res["n_folds_evaluated"],
            "param_consistency": res["param_consistency"],
            "fold_sharpes":      res["fold_sharpes"],
            "best_params":       res["recommended_params"],
            "oos_metrics":       res["oos_metrics"],
            "full_metrics":      full_m,
            "equity_curve":      f_eq,
        })

    if not strategy_results:
        raise HTTPException(status_code=422, detail="No strategies produced results for the given data")

    # 2. Buy & Hold baseline
    start_price = float(df["Close"].iloc[0])
    bh_eq = [
        {"date": str(row["Date"])[:10],
         "portfolio_value": round(ic * float(row["Close"]) / start_price, 2)}
        for _, row in df.iterrows()
    ]
    bh_metrics = _bt_metrics(bh_eq, [])

    # 3. Score and rank
    scores = _compute_weighted_scores(strategy_results)
    for r, s in zip(strategy_results, scores, strict=False):
        r["score"] = s
    ranked = sorted(strategy_results, key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(ranked):
        r["rank"] = i + 1

    winner = ranked[0]

    # 4. No strategy beats Buy & Hold?
    no_winner = all(
        float(r.get("oos_metrics", {}).get("sharpe_ratio", 0)) <= float(bh_metrics.get("sharpe_ratio", 0))
        for r in strategy_results
    )

    # 5. Stability & robustness for the top strategy
    stability  = _stability_analysis(df, winner["strategy_id"], winner["best_params"], ic, comm, slip)
    robustness = _robustness_check(df, winner["strategy_id"], winner["best_params"], ic, comm, slip)
    winner["stability"]  = stability
    winner["robustness"] = robustness

    # 6. Narrative
    narrative = _generate_narrative(winner, bh_metrics)

    # Thin non-winner equity curves
    for r in ranked[1:]:
        eq = r.get("equity_curve", [])
        if len(eq) > 200:
            step = max(1, len(eq) // 200)
            r["equity_curve"] = eq[::step]

    return {
        "symbol":               sym,
        "date_range":           {"start": str(df["Date"].iloc[0])[:10], "end": str(df["Date"].iloc[-1])[:10]},
        "n_strategies_tested":  len(strategy_results),
        "total_combos_tested":  sum(r.get("n_combos_tested", 0) * req.n_folds for r in strategy_results),
        "no_strategy_beats_bh": no_winner,
        "recommendation": {
            **narrative,
            "strategy_id":   winner["strategy_id"],
            "strategy_name": winner["strategy_name"],
            "best_params":   winner["best_params"],
            "score":         winner["score"],
            "oos_metrics":   winner["oos_metrics"],
            "full_metrics":  winner.get("full_metrics", {}),
            "equity_curve":  winner.get("equity_curve", []),
            "stability":     stability,
            "robustness":    robustness,
        },
        "all_strategies": [
            {
                "rank":             r["rank"],
                "strategy_id":      r["strategy_id"],
                "strategy_name":    r["strategy_name"],
                "category":         r["category"],
                "score":            r["score"],
                "best_params":      r["best_params"],
                "oos_metrics":      r["oos_metrics"],
                "full_metrics":     r.get("full_metrics", {}),
                "equity_curve":     r.get("equity_curve", []),
                "n_folds":          r.get("n_folds_evaluated", 0),
                "n_combos":         r.get("n_combos_tested", 0),
                "fold_sharpes":     r.get("fold_sharpes", []),
                "param_consistency": r.get("param_consistency", 0),
            }
            for r in ranked
        ],
        "buy_and_hold": {"metrics": bh_metrics, "equity_curve": bh_eq},
    }


# ── Stock price stream ────────────────────────────────────────────────────────

@app.get("/api/stock/stream")
async def stream_stock_price(symbol: str):
    """SSE endpoint — pushes a price tick every 2 seconds."""
    sym = symbol.upper().strip()

    async def generate():
        while True:
            try:
                fi = yf.Ticker(sym).fast_info
                price = fi.last_price
                prev = fi.previous_close
                change = price - prev
                change_pct = (change / prev * 100) if prev else 0.0
                payload = {
                    "symbol": sym,
                    "price": round(price, 4),
                    "prev_close": round(prev, 4),
                    "change": round(change, 4),
                    "change_pct": round(change_pct, 4),
                    "timestamp": now_syd_iso(),
                }
            except Exception as exc:
                payload = {"symbol": sym, "error": str(exc)}
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(2)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _safe_val(v) -> float | None:
    return None if (v is None or math.isnan(float(v))) else round(float(v), 4)


def _add_price_indicators(df, include_vwap: bool):
    """Add SMA20/50, EMA9, and (optionally) VWAP columns to an OHLCV frame.

    Shared by the intraday and history endpoints so the indicator math is
    defined in exactly one place.
    """
    close = df["Close"]
    df["sma20"] = close.rolling(20).mean()
    df["sma50"] = close.rolling(50).mean()
    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    if include_vwap:
        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        df["vwap"] = (typical * df["Volume"]).cumsum() / df["Volume"].cumsum()
    return df


def _bars_from_df(df, include_vwap: bool, time_slice: int):
    bars = []
    for ts, row in df.iterrows():
        bar = {
            "time": str(ts)[:time_slice],
            "price": round(float(row["Close"]), 4),
            "sma20": _safe_val(row["sma20"]),
            "sma50": _safe_val(row["sma50"]),
            "ema9":  _safe_val(row["ema9"]),
        }
        if include_vwap:
            bar["vwap"] = _safe_val(row["vwap"])
        bars.append(bar)
    return bars


@app.get("/api/stock/intraday")
def get_intraday(symbol: str):
    """1-minute OHLCV bars for today with SMA20/50, EMA9, and VWAP overlays."""
    sym = symbol.upper().strip()
    try:
        df = yf.Ticker(sym).history(period="1d", interval="1m")
        if df.empty:
            return {"symbol": sym, "bars": []}

        df = _add_price_indicators(df, include_vwap=True)
        bars = _bars_from_df(df, include_vwap=True, time_slice=16)
        return {"symbol": sym, "bars": bars}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# (period, interval) per timeframe — daily granularity up to 5Y, weekly for MAX
# to keep the payload responsive over multi-decade histories.
_HISTORY_TIMEFRAMES = {
    "1W":  ("5d",  "1d"),
    "1M":  ("1mo", "1d"),
    "3M":  ("3mo", "1d"),
    "6M":  ("6mo", "1d"),
    "1Y":  ("1y",  "1d"),
    "5Y":  ("5y",  "1d"),
    "MAX": ("max", "1wk"),
}


@app.get("/api/stock/history")
def get_stock_history(symbol: str, timeframe: str):
    """Daily/weekly OHLCV bars for a longer-range timeframe with SMA20/50 and EMA9 overlays.

    VWAP is intentionally omitted — it's only meaningful within a single session.
    """
    sym = symbol.upper().strip()
    tf = timeframe.upper().strip()
    if tf not in _HISTORY_TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Unknown timeframe: {timeframe}")

    cache_key = f"stock_history:{sym}:{tf}"
    cached = cache.get(cache_key)
    if cached:
        return cached

    period, interval = _HISTORY_TIMEFRAMES[tf]
    try:
        df = yf.Ticker(sym).history(period=period, interval=interval)
        if df.empty and period != "max":
            # Fall back to the broadest available range at the same resolution
            df = yf.Ticker(sym).history(period="max", interval=interval)
        if df.empty:
            return {"symbol": sym, "timeframe": tf, "bars": []}

        df = _add_price_indicators(df, include_vwap=False)
        bars = _bars_from_df(df, include_vwap=False, time_slice=10)
        result = {"symbol": sym, "timeframe": tf, "bars": bars}
        cache.set(cache_key, result, ttl=300)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
