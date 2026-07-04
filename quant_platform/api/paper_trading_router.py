"""Paper Trading Phase 4 API.

Endpoints
---------
POST /api/paper-trading/sessions              — start a session
GET  /api/paper-trading/sessions              — list sessions
GET  /api/paper-trading/sessions/{id}         — full session detail
PUT  /api/paper-trading/sessions/{id}/status  — pause / resume / complete
POST /api/paper-trading/sessions/{id}/run-step — one forward sim step
POST /api/paper-trading/run-all               — step every ACTIVE session
GET  /api/paper-trading/stats                 — aggregate stats

Safety: no broker API calls, no live orders, no LIVE_READY promotion.
"""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database
from ..core.timeutils import now_syd_iso
from ..paper_trading.definitions import (
    DEFAULT_SESSION_CONFIG,
    DEFAULT_INITIAL_CASH,
    VALID_TRANSITIONS,
    SessionStatus,
)
from ..paper_trading.session_runner import run_step
from ..strategy_discovery.definitions import StrategyStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/paper-trading", tags=["Paper Trading"])

_ALLOWED_CANDIDATE_STATUSES = {
    StrategyStatus.PAPER_TRADING_CANDIDATE.value,
    StrategyStatus.PAPER_TRADING.value,
}


# ── Request models ────────────────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    strategy_candidate_id: str
    initial_cash:           float = DEFAULT_INITIAL_CASH
    fee_rate:               float = DEFAULT_SESSION_CONFIG["fee_rate"]
    slippage_rate:          float = DEFAULT_SESSION_CONFIG["slippage_rate"]
    max_open_positions:     int   = DEFAULT_SESSION_CONFIG["max_open_positions"]
    max_position_pct:       float = DEFAULT_SESSION_CONFIG["max_position_pct"]
    min_cash_buffer_pct:    float = DEFAULT_SESSION_CONFIG["min_cash_buffer_pct"]
    allow_fractional_shares: bool = DEFAULT_SESSION_CONFIG["allow_fractional_shares"]
    notes:                  str   = ""


class StatusUpdateRequest(BaseModel):
    status: str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _session_detail(session_id: str) -> dict:
    session   = database.get_paper_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    candidate = database.get_strategy_candidate(session["strategy_candidate_id"])
    return {
        "session":         session,
        "candidate":       candidate,
        "positions":       database.get_paper_positions(session_id),
        "recent_signals":  database.get_paper_signals(session_id,  limit=20),
        "recent_orders":   database.get_paper_orders(session_id,   limit=20),
        "recent_trades":   database.get_paper_trades(session_id,   limit=20),
        "equity_curve":    database.get_paper_equity_curve(session_id),
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/sessions")
async def create_session(req: CreateSessionRequest):
    """Start a paper trading session from a strategy candidate."""
    candidate = database.get_strategy_candidate(req.strategy_candidate_id)
    if not candidate:
        raise HTTPException(404, "Strategy candidate not found")
    if candidate["status"] not in _ALLOWED_CANDIDATE_STATUSES:
        raise HTTPException(
            400,
            f"Candidate status must be one of {sorted(_ALLOWED_CANDIDATE_STATUSES)}, "
            f"got {candidate['status']!r}",
        )

    config = {
        "fee_rate":              req.fee_rate,
        "slippage_rate":         req.slippage_rate,
        "max_open_positions":    req.max_open_positions,
        "max_position_pct":      req.max_position_pct,
        "min_cash_buffer_pct":   req.min_cash_buffer_pct,
        "allow_fractional_shares": req.allow_fractional_shares,
    }

    session = database.create_paper_session(
        strategy_candidate_id=req.strategy_candidate_id,
        initial_cash=req.initial_cash,
        notes=req.notes,
        config=json.dumps(config),
    )

    # Mark session ACTIVE immediately
    database.update_paper_session(session["id"], {"status": "ACTIVE"})

    # Advance candidate to PAPER_TRADING (idempotent — already there if resumed)
    if candidate["status"] == StrategyStatus.PAPER_TRADING_CANDIDATE.value:
        database.set_strategy_candidate_status(
            req.strategy_candidate_id, StrategyStatus.PAPER_TRADING.value
        )

    return {
        "session_id": session["id"],
        "status":     "ACTIVE",
        "message":    (
            f"Paper trading session started for {candidate['name']} "
            f"with ${req.initial_cash:,.0f} initial cash"
        ),
    }


@router.get("/sessions")
def list_sessions(status: str | None = None, limit: int = 50, include_deleted: bool = False):
    """List paper trading sessions, optionally filtered by status.

    Soft-deleted sessions are hidden unless include_deleted=true.
    """
    return database.get_paper_sessions(status=status, limit=limit, include_deleted=include_deleted)


@router.get("/sessions/{session_id}")
def get_session(session_id: str):
    """Full session detail including candidate, positions, trades, signals, equity curve."""
    return _session_detail(session_id)


@router.put("/sessions/{session_id}/status")
def update_session_status(session_id: str, req: StatusUpdateRequest):
    """Pause, resume, complete, or fail a session."""
    session = database.get_paper_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if session.get("deleted_at"):
        raise HTTPException(410, "Session was deleted — status can no longer change")

    current = session["status"]
    allowed = VALID_TRANSITIONS.get(current, [])
    if req.status not in allowed:
        raise HTTPException(
            400,
            f"Cannot transition from {current!r} to {req.status!r}. "
            f"Allowed: {allowed}",
        )

    fields: dict = {"status": req.status, "updated_at": now_syd_iso()}
    if req.status in ("COMPLETED", "FAILED"):
        fields["ended_at"] = fields["updated_at"]

    database.update_paper_session(session_id, fields)
    return {"session_id": session_id, "status": req.status}


@router.post("/sessions/{session_id}/run-step")
async def run_session_step(session_id: str):
    """Run one forward simulation step for a session."""
    session = database.get_paper_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if session.get("deleted_at"):
        raise HTTPException(410, "Session was deleted — steps can no longer run")
    if session["status"] != SessionStatus.ACTIVE.value:
        raise HTTPException(400, f"Session is {session['status']!r} — must be ACTIVE")
    try:
        result = await asyncio.to_thread(run_step, session_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        logger.exception("run_step failed for session %s", session_id)
        raise HTTPException(500, f"Step failed: {exc}")

    # Market data unavailable — surface as 503 so the UI can display the error
    if result.get("error"):
        raise HTTPException(503, detail={
            "error":          result["error"],
            "detail":         result.get("detail", ""),
            "session_id":     session_id,
            "fetch_failures": result.get("fetch_failures", []),
        })

    # Already ran for this date — informational 409, not a failure
    if result.get("already_ran"):
        raise HTTPException(409, detail={
            "already_ran": True,
            "date":        result.get("date"),
            "session_id":  session_id,
            "equity":      result.get("equity"),
        })

    return result


@router.post("/run-all")
async def run_all_sessions():
    """Run one simulation step for every ACTIVE session."""
    active = database.get_paper_sessions(status="ACTIVE")
    results = []
    n_ok = n_error = n_skipped = 0
    for sess in active:
        try:
            res = await asyncio.to_thread(run_step, sess["id"])
            if res.get("error"):
                results.append({**res, "outcome": "error"})
                n_error += 1
            elif res.get("already_ran"):
                results.append({**res, "outcome": "skipped"})
                n_skipped += 1
            else:
                results.append({**res, "outcome": "ok"})
                n_ok += 1
        except Exception as exc:
            results.append({"session_id": sess["id"], "error": str(exc), "outcome": "error"})
            n_error += 1
    return {
        "stepped":  n_ok,
        "skipped":  n_skipped,
        "errors":   n_error,
        "total":    len(results),
        "results":  results,
    }


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    """Soft-delete an unreferenced session (hide it from listings and stats).

    Paper trading history that supports promotion decisions is immutable:
    deletion is refused (409) when the session is referenced by gate
    decisions, live-readiness evaluations, profitability validations,
    autonomous pipeline records, or any other promotion/audit record.
    Signals, orders, positions, trades, and equity rows are never removed.
    """
    session = database.get_paper_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if session.get("deleted_at"):
        return {"session_id": session_id, "deleted": True, "already_deleted": True}

    references = database.get_paper_session_references(session_id)
    if references:
        breakdown = "; ".join(f"{label}: {n}" for label, n in references.items())
        raise HTTPException(409, detail={
            "error":      "deletion_blocked",
            "session_id": session_id,
            "references": references,
            "message": (
                "Session cannot be deleted: it is evidence in the strategy "
                "promotion/audit trail and paper history is immutable. "
                f"Referenced by — {breakdown}."
            ),
        })

    database.soft_delete_paper_session(session_id, reason="deleted via API")
    return {
        "session_id":   session_id,
        "deleted":      True,
        "soft_deleted": True,
        "message": (
            "Session hidden from listings and stats; its trade, order, and "
            "equity history is preserved."
        ),
    }


@router.get("/stats")
def get_stats():
    """Aggregate stats across all paper trading sessions."""
    return database.get_paper_stats()
