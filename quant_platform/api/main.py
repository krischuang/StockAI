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
import logging
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import json

import yaml
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..core import cache, database

logger = logging.getLogger(__name__)

_CONFIG: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _CONFIG
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        _CONFIG = yaml.safe_load(config_path.read_text())
        database.init(_CONFIG["platform"]["database"])
        logger.info("Platform initialised from %s", config_path)
    yield


app = FastAPI(
    title="Quant Platform API",
    version="1.0.0",
    description="Institutional quantitative investment platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.post("/api/trader/run")
async def run_trader():
    if _trader_lock.locked():
        raise HTTPException(status_code=409, detail="A trader run is already in progress")
    async with _trader_lock:
        project_root = Path(__file__).parent.parent.parent
        # Prefer the venv Python so live_trader deps are always available
        venv_python = project_root / ".venv" / "bin" / "python3"
        executable = str(venv_python) if venv_python.exists() else sys.executable
        try:
            proc = await asyncio.create_subprocess_exec(
                executable, "-m", "live_trader.main",
                cwd=project_root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=300)
            except asyncio.TimeoutError:
                proc.kill()
                raise HTTPException(status_code=504, detail="Trader run timed out after 5 minutes")
            output = stdout.decode(errors="replace")
            if proc.returncode != 0:
                raise HTTPException(status_code=500, detail=output[-3000:])
            return {"status": "ok", "output": output[-3000:]}
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=traceback.format_exc()) from e


@app.get("/api/trader/status")
async def trader_status():
    return {"running": _trader_lock.locked()}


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
                    "timestamp": __import__("datetime").datetime.utcnow().isoformat() + "Z",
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


@app.get("/api/stock/intraday")
def get_intraday(symbol: str):
    """1-minute OHLCV bars for today with SMA20/50, EMA9, and VWAP overlays."""
    sym = symbol.upper().strip()
    try:
        df = yf.Ticker(sym).history(period="1d", interval="1m")
        if df.empty:
            return {"symbol": sym, "bars": []}

        close = df["Close"]
        df["sma20"] = close.rolling(20).mean()
        df["sma50"] = close.rolling(50).mean()
        df["ema9"] = close.ewm(span=9, adjust=False).mean()
        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        df["vwap"] = (typical * df["Volume"]).cumsum() / df["Volume"].cumsum()

        def _val(v) -> float | None:
            import math
            return None if (v is None or math.isnan(float(v))) else round(float(v), 4)

        bars = []
        for ts, row in df.iterrows():
            bars.append({
                "time": str(ts)[:16],
                "price": round(float(row["Close"]), 4),
                "sma20": _val(row["sma20"]),
                "sma50": _val(row["sma50"]),
                "ema9":  _val(row["ema9"]),
                "vwap":  _val(row["vwap"]),
            })
        return {"symbol": sym, "bars": bars}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
