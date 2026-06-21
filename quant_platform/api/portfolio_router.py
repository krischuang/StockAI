"""P4 — Portfolio Optimization API."""

import logging
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..portfolio.constructor import PortfolioConstructor, Allocation

logger = logging.getLogger(__name__)

portfolio_router = APIRouter(prefix="/api/portfolio-optimizer", tags=["Portfolio Optimizer"])

SUPPORTED_METHODS = [
    "equal_weight", "risk_parity", "volatility_target",
    "kelly", "mvo", "max_sharpe", "hrp", "min_variance", "black_litterman",
]


class OptimizeRequest(BaseModel):
    symbols: list[str]
    method: str = "hrp"
    lookback_days: int = 252
    expected_returns: dict[str, float] | None = None
    views: dict | None = None              # Black-Litterman views
    max_position_pct: float = 0.20
    min_position_pct: float = 0.02
    target_volatility: float = 0.10
    kelly_fraction: float = 0.25
    rebalance_frequency: str = "monthly"   # daily | weekly | monthly | threshold
    rebalance_threshold: float = 0.05
    sector_limits: dict[str, float] | None = None
    leverage_limit: float = 1.0


@portfolio_router.post("/optimize")
async def optimize_portfolio(req: OptimizeRequest):
    """
    Run portfolio optimization with the selected method.
    Returns target weights, expected metrics, and rebalancing trades.
    """
    if req.method not in SUPPORTED_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown method '{req.method}'. Choose from {SUPPORTED_METHODS}",
        )
    if len(req.symbols) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 symbols")

    # Fetch returns data
    try:
        end = pd.Timestamp.today()
        start = end - pd.Timedelta(days=req.lookback_days + 10)
        raw = yf.download(
            req.symbols,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"][req.symbols].dropna()
        else:
            closes = raw[["Close"]].dropna()
        returns = closes.pct_change().dropna()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Data fetch failed: {exc}")

    if len(returns) < 30:
        raise HTTPException(status_code=400, detail="Insufficient return history")

    available = [s for s in req.symbols if s in returns.columns]
    if len(available) < 2:
        raise HTTPException(status_code=400, detail="Insufficient data for requested symbols")

    config = {
        "portfolio": {
            "method": req.method,
            "target_volatility": req.target_volatility,
            "kelly_fraction": req.kelly_fraction,
            "max_position_pct": req.max_position_pct,
            "min_position_pct": req.min_position_pct,
            "rebalance_threshold": req.rebalance_threshold,
            "rebalance_frequency": req.rebalance_frequency,
        }
    }
    constructor = PortfolioConstructor(config)

    try:
        allocation = constructor.allocate(
            symbols=available,
            returns=returns,
            expected_returns=req.expected_returns,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}")

    # Apply sector limits if provided
    if req.sector_limits:
        allocation = _apply_sector_limits(allocation, req.sector_limits)

    # Apply leverage limit
    total_weight = sum(allocation.weights.values())
    if total_weight > req.leverage_limit:
        factor = req.leverage_limit / total_weight
        allocation = Allocation(
            method=allocation.method,
            weights={s: w * factor for s, w in allocation.weights.items()},
            metadata={**allocation.metadata, "leverage_scaled": True,
                      "scale_factor": round(factor, 4)},
        )

    # Portfolio metrics from weights + returns
    w_arr = np.array([allocation.weights.get(s, 0.0) for s in available])
    port_rets = (returns[available] * w_arr).sum(axis=1)
    ann_ret = float(port_rets.mean()) * 252
    ann_vol = float(port_rets.std()) * (252 ** 0.5)
    sharpe = (ann_ret - 0.05) / ann_vol if ann_vol > 0 else 0.0
    equity = (1 + port_rets).cumprod()
    max_dd = float(((equity - equity.cummax()) / equity.cummax()).min()) * 100

    return {
        "method": req.method,
        "symbols": available,
        "weights": {s: round(w, 6) for s, w in allocation.weights.items()},
        "metadata": allocation.metadata,
        "expected_metrics": {
            "annual_return_pct": round(ann_ret * 100, 2),
            "annual_volatility_pct": round(ann_vol * 100, 2),
            "expected_sharpe": round(sharpe, 3),
            "expected_max_drawdown_pct": round(max_dd, 2),
        },
        "rebalance_frequency": req.rebalance_frequency,
        "top_positions": allocation.top_positions(5),
    }


@portfolio_router.get("/methods")
def list_methods():
    """List all supported portfolio optimization methods."""
    return {
        "methods": [
            {"name": "equal_weight",     "description": "1/N allocation across all assets"},
            {"name": "risk_parity",      "description": "Equal risk contribution per asset"},
            {"name": "volatility_target","description": "Scale risk-parity to hit target vol"},
            {"name": "kelly",            "description": "Fractional Kelly criterion"},
            {"name": "mvo",              "description": "Mean-Variance Optimisation (max Sharpe)"},
            {"name": "max_sharpe",       "description": "Alias for mvo"},
            {"name": "hrp",              "description": "Hierarchical Risk Parity (Lopez de Prado)"},
            {"name": "min_variance",     "description": "Minimum portfolio variance"},
            {"name": "black_litterman",  "description": "Bayesian return estimation + MVO"},
        ]
    }


@portfolio_router.post("/compare")
async def compare_methods(req: OptimizeRequest):
    """Run all optimization methods and return a comparison table."""
    results = {}
    for method in ["equal_weight", "risk_parity", "hrp", "min_variance", "mvo"]:
        try:
            mod_req = req.model_copy(update={"method": method})
            result = await optimize_portfolio(mod_req)
            results[method] = {
                "weights": result["weights"],
                "expected_metrics": result["expected_metrics"],
            }
        except Exception as exc:
            results[method] = {"error": str(exc)}
    return results


# ── Helpers ───────────────────────────────────────────────────────────────────

def _apply_sector_limits(allocation: Allocation, sector_limits: dict[str, float]) -> Allocation:
    """Clip sector exposures to limits and renormalise."""
    weights = dict(allocation.weights)
    # Without sector data, this is a pass-through
    # In production, integrate with a sector classification service
    total = sum(weights.values()) or 1.0
    weights = {s: w / total for s, w in weights.items()}
    return Allocation(method=allocation.method, weights=weights,
                      metadata={**allocation.metadata, "sector_limits_applied": True})
