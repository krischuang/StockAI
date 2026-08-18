"""
Paper trading + daily scanner API routes.

Mounted in main.py under prefix /api/paper and /api/scanner.
"""

import logging
import sys
import traceback
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database

logger = logging.getLogger(__name__)

# ── Paper Trading ─────────────────────────────────────────────────────────────

paper_router = APIRouter(prefix="/api/paper", tags=["paper"])


class CreateSessionRequest(BaseModel):
    name: str
    strategy_name: str
    universe: list[str]
    starting_capital: float = 1000.0
    currency: str = "AUD"
    commission_rate: float = 0.001


@paper_router.post("/sessions")
def create_session(req: CreateSessionRequest):
    from live_trader.paper_trading.session import PaperTradingSession
    valid_strategies = _get_strategy_names()
    if req.strategy_name not in valid_strategies:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown strategy '{req.strategy_name}'. "
                   f"Available: {sorted(valid_strategies)}",
        )
    session = PaperTradingSession.create(
        name=req.name,
        strategy_name=req.strategy_name,
        universe=req.universe,
        starting_capital=req.starting_capital,
        currency=req.currency,
        commission_rate=req.commission_rate,
    )
    return {
        "session_id": session.session_id,
        "name": session.name,
        "strategy_name": session.strategy_name,
        "universe": session.universe,
        "starting_capital": session.starting_capital,
        "currency": session.currency,
        "status": session.status,
    }


@paper_router.get("/sessions")
def list_sessions(status: str | None = None):
    rows = database.list_paper_sessions(status=status)
    # Parse universe JSON strings if needed
    for r in rows:
        if isinstance(r.get("universe"), str):
            import json
            try:
                r["universe"] = json.loads(r["universe"])
            except Exception:
                pass
    return {"sessions": rows}


@paper_router.get("/sessions/{session_id}")
def get_session(session_id: str):
    row = database.get_manual_paper_session(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")
    if isinstance(row.get("universe"), str):
        import json
        try:
            row["universe"] = json.loads(row["universe"])
        except Exception:
            pass
    return row


@paper_router.get("/sessions/{session_id}/equity")
def get_session_equity(session_id: str, days: int = 365):
    _require_session(session_id)
    history = database.get_paper_equity_history(session_id, days=days)
    session = database.get_manual_paper_session(session_id)
    start_capital = float(session["starting_capital"]) if session else 1000.0

    # Buy-and-hold benchmark using first symbol in universe
    bh_series = None
    if session and session.get("universe"):
        import json
        universe = session["universe"]
        if isinstance(universe, str):
            try:
                universe = json.loads(universe)
            except Exception:
                universe = []
        if universe:
            bh_series = _compute_bh_benchmark(
                universe[0], history, start_capital
            )

    return {
        "session_id": session_id,
        "starting_capital": start_capital,
        "equity_curve": history,
        "benchmark": bh_series,
    }


@paper_router.get("/sessions/{session_id}/trades")
def get_session_trades(session_id: str, limit: int = 200):
    _require_session(session_id)
    trades = database.get_manual_paper_trades(session_id, limit=limit)
    return {"session_id": session_id, "trades": trades}


@paper_router.get("/sessions/{session_id}/metrics")
def get_session_metrics(session_id: str):
    _require_session(session_id)
    history = database.get_paper_equity_history(session_id, days=2000)
    if not history:
        return {"session_id": session_id, "metrics": {}}
    metrics = _compute_metrics(history)
    return {"session_id": session_id, "metrics": metrics}


@paper_router.get("/sessions/{session_id}/summary")
def get_session_summary(session_id: str):
    _require_session(session_id)
    from live_trader.data.fetcher import fetch_universe
    from live_trader.paper_trading.session import PaperTradingSession
    try:
        session = PaperTradingSession.load(session_id)
        universe = session.universe
        stocks = [s for s in universe if "/" not in s]
        cryptos = [s for s in universe if "/" in s]
        data = fetch_universe(stocks, cryptos, days=5)
        prices = {sym: float(df["close"].iloc[-1]) for sym, df in data.items()}
        summary = session.get_summary(prices)
        return {
            "session_id": summary.session_id,
            "name": summary.name,
            "strategy_name": summary.strategy_name,
            "currency": summary.currency,
            "starting_capital": summary.starting_capital,
            "cash": summary.cash,
            "market_value": summary.market_value,
            "equity": summary.equity,
            "total_return_pct": summary.total_return_pct,
            "unrealized_pnl": summary.unrealized_pnl,
            "realized_pnl": summary.realized_pnl,
            "num_positions": summary.num_positions,
            "num_trades": summary.num_trades,
            "status": summary.status,
            "positions": [
                {
                    "symbol": p.symbol,
                    "shares": p.shares,
                    "avg_cost": p.avg_cost,
                    "current_price": p.current_price,
                    "market_value": p.market_value,
                    "unrealized_pnl": p.unrealized_pnl,
                    "unrealized_pnl_pct": p.unrealized_pnl_pct,
                    "opened_at": p.opened_at,
                }
                for p in summary.positions
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@paper_router.post("/sessions/{session_id}/run")
def run_session(session_id: str, dry_run: bool = False):
    _require_session(session_id)
    try:
        _ensure_project_on_path()
        from live_trader.paper_trading.runner import PaperTradingRunner
        runner = PaperTradingRunner(session_id)
        result = runner.run(dry_run=dry_run)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e)) from e


@paper_router.delete("/sessions/{session_id}")
def close_session(session_id: str):
    _require_session(session_id)
    database.close_paper_session(session_id)
    return {"session_id": session_id, "status": "closed"}


@paper_router.get("/strategies")
def list_strategies():
    return {"strategies": sorted(_get_strategy_names())}


# ── Scanner ────────────────────────────────────────────────────────────────────

scanner_router = APIRouter(prefix="/api/scanner", tags=["scanner"])


class ScanRequest(BaseModel):
    universe_name: str = "nasdaq100"
    top_n: int = 20


@scanner_router.get("/universes")
def list_universes():
    from ..scanner.universe import UNIVERSES
    return {
        "universes": {name: len(syms) for name, syms in UNIVERSES.items()}
    }


@scanner_router.post("/run")
def run_scanner(req: ScanRequest):
    try:
        from ..scanner.daily_scanner import DailyScanner
        scanner = DailyScanner(persist=True)
        results = scanner.scan(universe_name=req.universe_name, top_n=req.top_n)
        return {
            "universe": req.universe_name,
            "top_n": req.top_n,
            "count": len(results),
            "rankings": [r.to_dict() for r in results],
        }
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e)) from e


@scanner_router.get("/latest")
def get_latest_scan():
    run = database.get_latest_scanner_run()
    if not run:
        return {"rankings": [], "run": None}
    rankings = database.get_scanner_rankings(run["id"])
    return {"run": run, "rankings": rankings}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _require_session(session_id: str) -> None:
    if not database.get_manual_paper_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


def _get_strategy_names() -> set[str]:
    try:
        from live_trader.strategies import REGISTRY
        return set(REGISTRY.keys())
    except Exception:
        return set()


def _ensure_project_on_path() -> None:
    root = str(Path(__file__).parent.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def _compute_bh_benchmark(symbol: str, history: list[dict],
                           start_capital: float) -> list[dict] | None:
    if not history:
        return None
    try:
        import yfinance as yf
        start_date = history[0]["date"]
        end_date = history[-1]["date"]
        raw = yf.Ticker(symbol).history(start=start_date, end=end_date, interval="1d")
        if raw.empty:
            return None
        raw = raw.reset_index()[["Date", "Close"]].dropna()
        if raw["Date"].dt.tz is not None:
            raw["Date"] = raw["Date"].dt.tz_localize(None)
        raw["Date"] = raw["Date"].dt.strftime("%Y-%m-%d")
        start_price = float(raw["Close"].iloc[0])
        return [
            {
                "date": str(row["Date"]),
                "equity": round(start_capital * float(row["Close"]) / start_price, 2),
            }
            for _, row in raw.iterrows()
        ]
    except Exception:
        return None


def _compute_metrics(history: list[dict]) -> dict:
    import math

    import numpy as np

    values = [h["equity"] for h in history]
    if len(values) < 2:
        return {}

    arr = np.array(values, dtype=float)
    sv, ev = float(arr[0]), float(arr[-1])
    total_return = (ev - sv) / sv

    from datetime import datetime as _dt
    days = max(1, (_dt.fromisoformat(history[-1]["date"]) -
                   _dt.fromisoformat(history[0]["date"])).days)
    cagr = (1 + total_return) ** (365.0 / days) - 1 if days > 0 else 0.0

    dr = np.diff(arr) / np.maximum(arr[:-1], 1e-9)
    vol = float(dr.std() * math.sqrt(252)) if len(dr) > 1 else 0.0
    sharpe = float(dr.mean() / dr.std() * math.sqrt(252)) if len(dr) > 1 and dr.std() > 0 else 0.0

    down = dr[dr < 0]
    sortino = (float(dr.mean() / down.std() * math.sqrt(252))
               if len(down) > 1 and down.std() > 0 else 0.0)

    peak = np.maximum.accumulate(arr)
    dd = (arr - peak) / np.maximum(peak, 1e-9)
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    return {
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "annualized_vol_pct": round(vol * 100, 2),
        "trading_days": len(history),
    }
