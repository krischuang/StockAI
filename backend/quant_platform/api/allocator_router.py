"""Capital Allocation API — /api/allocate"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..portfolio.allocator import (
    AllocationMethod,
    CapitalAllocator,
    StrategyProfile,
)
from ..core import database

router = APIRouter(prefix="/api/allocate", tags=["allocate"])


class AllocateRequest(BaseModel):
    method: str = "risk_parity"
    total_capital: float = 1_000_000.0
    max_weight: float = 0.40
    min_weight: float = 0.05
    profiles: list[dict]
    corr_matrix: list[list[float]] | None = None


@router.post("")
def run_allocation(req: AllocateRequest):
    try:
        profiles = [StrategyProfile(**p) for p in req.profiles]
    except Exception as e:
        raise HTTPException(422, f"Invalid profile data: {e}")

    import numpy as np
    corr = np.array(req.corr_matrix) if req.corr_matrix else None

    allocator = CapitalAllocator(
        method=req.method,
        total_capital=req.total_capital,
        max_weight=req.max_weight,
        min_weight=req.min_weight,
    )
    try:
        result = allocator.allocate(profiles, corr)
    except Exception as e:
        raise HTTPException(500, str(e))

    # Persist
    try:
        database.save_strategy_allocation(
            method=req.method,
            total_capital=req.total_capital,
            weights=result.strategy_weights,
            capital_alloc=result.capital_allocation,
            portfolio_sharpe=result.portfolio_sharpe,
            portfolio_return=result.expected_portfolio_return,
            portfolio_vol=result.expected_portfolio_volatility,
        )
    except Exception:
        pass

    return result.to_dict()


@router.get("/methods")
def list_methods():
    return {"methods": [m.value for m in AllocationMethod]}


@router.get("/history")
def allocation_history(limit: int = 30):
    return database.get_strategy_allocation_history(limit=limit)


@router.get("/latest")
def latest_allocation():
    alloc = database.get_latest_strategy_allocation()
    if not alloc:
        return {}
    return alloc
