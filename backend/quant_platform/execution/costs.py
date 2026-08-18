"""
Transaction Cost Engine.

Models the full cost of executing a trade:
  commission     — broker fee (bps of notional)
  spread         — half-spread crossing cost (bps)
  slippage       — market-impact slippage (bps, fixed component)
  market_impact  — square-root model: bps × sqrt(participation_rate)
  borrow_fee     — annualised short-borrow fee (bps/year → per-day)
  funding_rate   — overnight funding on leveraged positions (bps/day)

CostBreakdown stores each component separately so callers can inspect
total_cost, gross_return, and net_return independently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class CostConfig:
    commission_bps: float = 5.0         # both sides; 5 bps per leg is typical
    spread_bps: float = 2.0             # half-spread per leg
    slippage_bps: float = 3.0           # fixed slippage per leg
    market_impact_bps: float = 10.0     # coefficient in sqrt-model
    borrow_fee_bps_annual: float = 50.0 # annualised short-borrow (bps)
    funding_rate_bps_daily: float = 0.5 # overnight funding per day held


# ── Output ────────────────────────────────────────────────────────────────────

@dataclass
class CostBreakdown:
    notional: float              # trade size in $
    commission: float            # $ commission
    spread_cost: float           # $ half-spread
    slippage_cost: float         # $ fixed slippage
    market_impact_cost: float    # $ sqrt market-impact
    borrow_cost: float           # $ borrow fee (shorts only)
    funding_cost: float          # $ overnight funding
    total_cost: float            # $ sum of all above
    gross_return: float          # % return before costs
    net_return: float            # % return after costs (can be negative)

    def to_dict(self) -> dict:
        return {
            "notional": round(self.notional, 2),
            "commission_bps": round(self.commission / self.notional * 10_000, 3) if self.notional else 0,
            "spread_bps": round(self.spread_cost / self.notional * 10_000, 3) if self.notional else 0,
            "slippage_bps": round(self.slippage_cost / self.notional * 10_000, 3) if self.notional else 0,
            "market_impact_bps": round(self.market_impact_cost / self.notional * 10_000, 3) if self.notional else 0,
            "borrow_bps": round(self.borrow_cost / self.notional * 10_000, 3) if self.notional else 0,
            "funding_bps": round(self.funding_cost / self.notional * 10_000, 3) if self.notional else 0,
            "total_cost": round(self.total_cost, 4),
            "total_cost_bps": round(self.total_cost / self.notional * 10_000, 3) if self.notional else 0,
            "gross_return_pct": round(self.gross_return * 100, 4),
            "net_return_pct": round(self.net_return * 100, 4),
        }


# ── Engine ────────────────────────────────────────────────────────────────────

class TransactionCostEngine:
    """
    Computes a full cost breakdown for a single trade leg.

    Parameters
    ──────────
    config          CostConfig (or dict)
    adv_shares      average daily volume in shares (used by market-impact model;
                    if unknown, pass 0 to disable the sqrt term)
    """

    def __init__(self, config: CostConfig | dict | None = None) -> None:
        if isinstance(config, dict):
            self.cfg = _config_from_dict(config)
        elif config is None:
            self.cfg = CostConfig()
        else:
            self.cfg = config

    def compute(
        self,
        *,
        price: float,
        quantity: float,
        side: Literal["buy", "sell"],
        gross_return: float = 0.0,
        adv_shares: float = 0.0,
        holding_days: int = 1,
    ) -> CostBreakdown:
        """
        Compute costs for a trade leg.

        Parameters
        ──────────
        price         execution price
        quantity      shares / units traded
        side          "buy" or "sell"
        gross_return  raw P&L as a fraction (e.g. 0.02 = +2%)
        adv_shares    ADV in shares; used to compute participation rate
        holding_days  days position held (affects borrow and funding)
        """
        notional = price * quantity
        if notional <= 0:
            return CostBreakdown(
                notional=0, commission=0, spread_cost=0, slippage_cost=0,
                market_impact_cost=0, borrow_cost=0, funding_cost=0,
                total_cost=0, gross_return=gross_return, net_return=gross_return,
            )

        _bps = 1e-4

        commission = notional * self.cfg.commission_bps * _bps
        spread_cost = notional * self.cfg.spread_bps * _bps
        slippage_cost = notional * self.cfg.slippage_bps * _bps

        # Square-root market-impact model:  impact = coefficient × sqrt(Q / ADV)
        if adv_shares > 0 and quantity > 0:
            participation = quantity / adv_shares
            market_impact_cost = (
                notional * self.cfg.market_impact_bps * _bps * math.sqrt(participation)
            )
        else:
            market_impact_cost = 0.0

        # Borrow fee applies only to short positions held overnight
        borrow_cost = 0.0
        if side == "sell" and holding_days > 0:
            daily_borrow = self.cfg.borrow_fee_bps_annual * _bps / 252
            borrow_cost = notional * daily_borrow * holding_days

        # Overnight funding cost (leveraged positions)
        funding_cost = notional * self.cfg.funding_rate_bps_daily * _bps * holding_days

        total_cost = (
            commission + spread_cost + slippage_cost
            + market_impact_cost + borrow_cost + funding_cost
        )

        net_return = gross_return - (total_cost / notional)

        return CostBreakdown(
            notional=notional,
            commission=commission,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            market_impact_cost=market_impact_cost,
            borrow_cost=borrow_cost,
            funding_cost=funding_cost,
            total_cost=total_cost,
            gross_return=gross_return,
            net_return=net_return,
        )

    def net_return(
        self,
        price: float,
        quantity: float,
        side: Literal["buy", "sell"],
        gross_return: float,
        adv_shares: float = 0.0,
        holding_days: int = 1,
    ) -> float:
        """Convenience wrapper returning only net_return."""
        bd = self.compute(
            price=price, quantity=quantity, side=side,
            gross_return=gross_return, adv_shares=adv_shares,
            holding_days=holding_days,
        )
        return bd.net_return

    def total_cost_bps(
        self,
        price: float,
        quantity: float,
        side: Literal["buy", "sell"],
        adv_shares: float = 0.0,
        holding_days: int = 1,
    ) -> float:
        """Return total cost in basis points (no gross_return needed)."""
        bd = self.compute(
            price=price, quantity=quantity, side=side,
            adv_shares=adv_shares, holding_days=holding_days,
        )
        return bd.total_cost / bd.notional * 10_000 if bd.notional > 0 else 0.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def _config_from_dict(d: dict) -> CostConfig:
    valid = {f for f in CostConfig.__dataclass_fields__}
    return CostConfig(**{k: v for k, v in d.items() if k in valid})
