"""
Phase 5.0 — Portfolio Risk, Capital Allocation & Ledger API Router.

Endpoints
---------
GET  /api/portfolio-risk/allocations
GET  /api/portfolio-risk/allocations/latest
GET  /api/portfolio-risk/allocations/history/{strategy_id}
GET  /api/portfolio-risk/config
PUT  /api/portfolio-risk/config
GET  /api/portfolio-risk/rejections
GET  /api/portfolio-risk/ledger
GET  /api/portfolio-risk/equity-curve
GET  /api/portfolio-risk/metrics
GET  /api/portfolio-risk/summary

Safety guarantees
-----------------
  - No live trading — this router only reads/writes paper-trading allocation,
    risk-limit, and ledger state.
  - Never imports or constructs IBKRLiveBrokerAdapter.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..core import database
from ..portfolio_risk import metrics as portfolio_metrics
from ..portfolio_risk.risk_limits import PortfolioRiskLimits

router = APIRouter(prefix="/api/portfolio-risk", tags=["Portfolio Risk"])

DISCLAIMER = (
    "Portfolio paper performance does not guarantee live trading profitability. "
    "Paper execution, fills, and slippage may differ from live markets."
)


class PortfolioRiskConfigUpdate(BaseModel):
    max_total_gross_exposure_pct: Optional[float] = None
    max_total_net_exposure_pct: Optional[float] = None
    max_exposure_per_symbol_pct: Optional[float] = None
    max_exposure_per_strategy_pct: Optional[float] = None
    max_exposure_per_sector_pct: Optional[float] = None
    max_concurrent_positions: Optional[int] = None
    max_daily_portfolio_loss_pct: Optional[float] = None
    max_weekly_portfolio_loss_pct: Optional[float] = None
    max_monthly_drawdown_pct: Optional[float] = None
    max_correlated_strategy_exposure_pct: Optional[float] = None
    min_order_notional: Optional[float] = None
    cash_reserve_pct: Optional[float] = None
    default_starting_capital: Optional[float] = None
    enabled: Optional[bool] = None


@router.get("/allocations")
def get_allocations(trading_date: Optional[str] = None):
    return {"allocations": database.get_latest_portfolio_allocations(trading_date), "disclaimer": DISCLAIMER}


@router.get("/allocations/latest")
def get_latest_allocations():
    return {"allocations": database.get_latest_portfolio_allocations(), "disclaimer": DISCLAIMER}


@router.get("/allocations/history/{strategy_id}")
def get_allocation_history(strategy_id: str, limit: int = 60):
    return {"strategy_id": strategy_id, "history": database.get_portfolio_allocation_history(strategy_id, limit=limit)}


@router.get("/config")
def get_config():
    cfg = database.get_portfolio_risk_config()
    limits = PortfolioRiskLimits.from_dict(cfg.get("limits_json") or {})
    return {
        "limits": limits.to_dict(),
        "allocation_weights": cfg.get("allocation_weights_json") or {},
        "cash_reserve_pct": cfg.get("cash_reserve_pct", 0.05),
        "default_starting_capital": cfg.get("default_starting_capital", 100_000.0),
        "enabled": bool(cfg.get("enabled", 1)),
        "updated_at": cfg.get("updated_at"),
    }


@router.put("/config")
def update_config(req: PortfolioRiskConfigUpdate):
    cfg = database.get_portfolio_risk_config()
    limits = PortfolioRiskLimits.from_dict(cfg.get("limits_json") or {})
    limit_fields = req.model_dump(exclude={"cash_reserve_pct", "default_starting_capital", "enabled"}, exclude_none=True)

    for field_name, value in limit_fields.items():
        if field_name.endswith("_pct") and value is not None and not (0 <= value <= 3.0):
            raise HTTPException(400, f"{field_name}={value} is out of a sane range (0-3.0)")
        setattr(limits, field_name, value)

    update_fields: dict = {"limits_json": limits.to_dict()}
    if req.cash_reserve_pct is not None:
        if not (0 <= req.cash_reserve_pct <= 1.0):
            raise HTTPException(400, "cash_reserve_pct must be between 0 and 1.0")
        update_fields["cash_reserve_pct"] = req.cash_reserve_pct
    if req.default_starting_capital is not None:
        if req.default_starting_capital <= 0:
            raise HTTPException(400, "default_starting_capital must be positive")
        update_fields["default_starting_capital"] = req.default_starting_capital
    if req.enabled is not None:
        update_fields["enabled"] = int(req.enabled)

    database.update_portfolio_risk_config(**update_fields)
    return {"message": "Portfolio risk config updated", "limits": limits.to_dict()}


@router.get("/rejections")
def get_rejections(strategy_id: Optional[str] = None, trading_date: Optional[str] = None, limit: int = 200):
    return {"rejections": database.get_portfolio_risk_rejections(strategy_id, trading_date, limit=limit)}


@router.get("/ledger")
def get_ledger(
    strategy_id: Optional[str] = None, symbol: Optional[str] = None, entry_type: Optional[str] = None,
    start_date: Optional[str] = None, end_date: Optional[str] = None, limit: int = 500,
):
    return {
        "entries": database.get_portfolio_ledger_entries(
            strategy_id=strategy_id, symbol=symbol, entry_type=entry_type,
            start_date=start_date, end_date=end_date, limit=limit,
        ),
        "disclaimer": DISCLAIMER,
    }


@router.get("/equity-curve")
def get_equity_curve(start_date: Optional[str] = None, end_date: Optional[str] = None):
    return {"equity_curve": portfolio_metrics.compute_equity_curve(start_date, end_date), "disclaimer": DISCLAIMER}


@router.get("/metrics")
def get_metrics(lookback_days: int = 90):
    return {**portfolio_metrics.compute_portfolio_metrics(lookback_days), "disclaimer": DISCLAIMER}


@router.get("/summary")
def get_summary():
    """Combined payload for the dashboard's Portfolio tab in one round trip."""
    return {
        "allocations": database.get_latest_portfolio_allocations(),
        "metrics": portfolio_metrics.compute_portfolio_metrics(),
        "rejections": database.get_portfolio_risk_rejections(limit=50),
        "config": get_config(),
        "disclaimer": DISCLAIMER,
    }
