"""
Safety Guardrails API.

Endpoints
─────────
  GET  /api/safety/config          → current SafetyConfig
  POST /api/safety/config          → update SafetyConfig
  GET  /api/safety/kill-switch     → kill switch state
  POST /api/safety/kill-switch/enable   → enable kill switch
  POST /api/safety/kill-switch/disable  → disable kill switch
  GET  /api/safety/violations      → recent violation log
  POST /api/safety/validate        → dry-run an order through guardrails
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database
from ..execution.safety import (
    OrderContext,
    SafetyConfig,
    SafetyGuardrails,
    disable_kill_switch,
    enable_kill_switch,
    kill_switch_active,
)
from ..execution.modes import TradingMode

router = APIRouter(prefix="/api/safety", tags=["safety"])

# Module-level guardrails instance (shared config)
_guardrails = SafetyGuardrails()


# ── Config endpoints ──────────────────────────────────────────────────────────

@router.get("/config")
def get_config() -> dict:
    cfg = _guardrails.cfg
    return {
        "max_daily_loss_pct": cfg.max_daily_loss_pct,
        "max_drawdown_pct": cfg.max_drawdown_pct,
        "max_position_size_pct": cfg.max_position_size_pct,
        "max_order_size_pct": cfg.max_order_size_pct,
        "max_open_positions": cfg.max_open_positions,
        "max_trades_per_day": cfg.max_trades_per_day,
        "max_leverage": cfg.max_leverage,
        "allowed_symbols": cfg.allowed_symbols,
        "blocked_symbols": cfg.blocked_symbols,
        "market_hours_check": cfg.market_hours_check,
        "market_open_utc": cfg.market_open_utc,
        "market_close_utc": cfg.market_close_utc,
    }


class ConfigUpdate(BaseModel):
    max_daily_loss_pct: float | None = None
    max_drawdown_pct: float | None = None
    max_position_size_pct: float | None = None
    max_order_size_pct: float | None = None
    max_open_positions: int | None = None
    max_trades_per_day: int | None = None
    max_leverage: float | None = None
    allowed_symbols: list[str] | None = None
    blocked_symbols: list[str] | None = None
    market_hours_check: bool | None = None
    market_open_utc: str | None = None
    market_close_utc: str | None = None


@router.post("/config")
def update_config(body: ConfigUpdate) -> dict:
    cfg = _guardrails.cfg
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(cfg, field, value)
    return {"status": "updated", "config": get_config()}


# ── Kill switch endpoints ─────────────────────────────────────────────────────

@router.get("/kill-switch")
def get_kill_switch() -> dict:
    state = database.get_kill_switch_state()
    return {
        "active": kill_switch_active(),
        "db_state": state,
    }


class KillSwitchAction(BaseModel):
    reason: str = ""
    by: str = "api"


@router.post("/kill-switch/enable")
def enable_ks(body: KillSwitchAction) -> dict:
    enable_kill_switch(reason=body.reason, by=body.by)
    return {"status": "enabled", "reason": body.reason, "enabled_by": body.by}


@router.post("/kill-switch/disable")
def disable_ks(body: KillSwitchAction) -> dict:
    disable_kill_switch(by=body.by)
    return {"status": "disabled", "disabled_by": body.by}


# ── Violation log ─────────────────────────────────────────────────────────────

@router.get("/violations")
def get_violations(symbol: str | None = None, limit: int = 100) -> dict:
    violations = database.get_safety_violations(symbol=symbol, limit=limit)
    return {"count": len(violations), "violations": violations}


# ── Dry-run validate ──────────────────────────────────────────────────────────

class ValidateRequest(BaseModel):
    symbol: str
    side: str
    quantity: float
    price: float
    equity: float
    cash: float
    open_positions: dict[str, float] = {}
    daily_realised_pnl: float = 0.0
    peak_equity: float | None = None
    trades_today: int = 0
    mode: str = "live"
    strategy_id: str = ""


@router.post("/validate")
def validate_order(body: ValidateRequest) -> dict:
    try:
        mode = TradingMode(body.mode)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {body.mode}")

    context = OrderContext(
        equity=body.equity,
        cash=body.cash,
        open_positions=body.open_positions,
        daily_realised_pnl=body.daily_realised_pnl,
        peak_equity=body.peak_equity if body.peak_equity is not None else body.equity,
        trades_today=body.trades_today,
        mode=mode,
    )

    result = _guardrails.validate(
        symbol=body.symbol,
        side=body.side,
        quantity=body.quantity,
        price=body.price,
        context=context,
        strategy_id=body.strategy_id,
    )

    return {
        "approved": result.approved,
        "violations": result.violations,
        "warnings": result.warnings,
        "rejection_reason": result.rejection_reason,
        "kill_switch_active": kill_switch_active(),
    }
