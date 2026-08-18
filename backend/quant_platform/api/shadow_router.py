"""
Shadow Trading Session API.

Endpoints
─────────
  POST /api/shadow/sessions              → create session
  GET  /api/shadow/sessions              → list sessions
  GET  /api/shadow/sessions/{id}         → session detail + metrics
  POST /api/shadow/sessions/{id}/close   → close session
  GET  /api/shadow/sessions/{id}/orders  → session orders
  GET  /api/shadow/sessions/{id}/fills   → session fills
  GET  /api/shadow/sessions/{id}/positions → current positions
  GET  /api/shadow/sessions/{id}/pnl     → daily PnL history
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database
from ..shadow.session import ShadowSessionManager

router = APIRouter(prefix="/api/shadow", tags=["shadow"])

_mgr = ShadowSessionManager()


# ── Session CRUD ──────────────────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    strategy_id: str
    strategy_name: str
    universe: list[str]
    starting_capital: float = 100_000.0
    commission_rate: float = 0.001
    slippage_pct: float = 0.001


@router.post("/sessions")
def create_session(body: CreateSessionRequest) -> dict:
    session = _mgr.create_session(
        strategy_id=body.strategy_id,
        strategy_name=body.strategy_name,
        universe=body.universe,
        starting_capital=body.starting_capital,
        commission_rate=body.commission_rate,
        slippage_pct=body.slippage_pct,
    )
    return {
        "session_id": session.session_id,
        "strategy_id": session.strategy_id,
        "strategy_name": session.strategy_name,
        "starting_capital": session.starting_capital,
        "created_at": session.created_at,
        "status": session.status,
    }


@router.get("/sessions")
def list_sessions(status: str | None = None) -> dict:
    sessions = _mgr.list_sessions(status=status)
    return {"count": len(sessions), "sessions": sessions}


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = _mgr.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    metrics = _mgr.compute_metrics(session_id)
    return {
        "session": session,
        "metrics": metrics.to_dict() if metrics else None,
    }


class CloseRequest(BaseModel):
    reason: str = "manual"


@router.post("/sessions/{session_id}/close")
def close_session(session_id: str, body: CloseRequest) -> dict:
    session = _mgr.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    metrics = _mgr.close_session(session_id, reason=body.reason)
    return {
        "status": "closed",
        "session_id": session_id,
        "reason": body.reason,
        "metrics": metrics.to_dict() if metrics else None,
    }


# ── Session data ──────────────────────────────────────────────────────────────

@router.get("/sessions/{session_id}/orders")
def get_orders(session_id: str, status: str | None = None) -> dict:
    orders = database.get_shadow_orders(session_id, status=status)
    return {"session_id": session_id, "count": len(orders), "orders": orders}


@router.get("/sessions/{session_id}/fills")
def get_fills(session_id: str) -> dict:
    fills = database.get_shadow_fills(session_id)
    return {"session_id": session_id, "count": len(fills), "fills": fills}


@router.get("/sessions/{session_id}/positions")
def get_positions(session_id: str) -> dict:
    positions = database.get_shadow_positions(session_id)
    return {"session_id": session_id, "count": len(positions), "positions": positions}


@router.get("/sessions/{session_id}/pnl")
def get_pnl_history(session_id: str) -> dict:
    snapshots = database.get_shadow_pnl_snapshots(session_id)
    return {"session_id": session_id, "count": len(snapshots), "pnl_history": snapshots}
