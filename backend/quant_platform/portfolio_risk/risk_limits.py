"""
Portfolio-level risk limits and exposure tracking (Phase 5.0).

Two enforcement points exist for these limits:
  1. Pre-order: PortfolioRiskChecker.check_preorder() gates order *generation*
     against the per-strategy caps an AllocationResult already computed
     (allocator.py) — cheap, no cross-strategy state needed.
  2. Last-mile: ExposureTracker, threaded through the order *submission* loop
     (execution/ibkr_paper_pipeline.py::submit_decision), catches the case
     where several individually-fine decisions collectively breach a
     portfolio-wide cap (e.g. five strategies each under their own strategy
     cap, but summing past the global gross-exposure cap).

Sector and correlated-strategy limits are accepted but unenforced (None) —
no sector or correlation data source exists in this codebase yet. They are
wired here so a future data source only needs to populate the field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..core import database
from ..core.timeutils import now_syd

# ── Rejection reason constants (also used as `limit_type` in DB rows) ──────

LIMIT_GROSS_EXPOSURE = "gross_exposure_cap"
LIMIT_NET_EXPOSURE = "net_exposure_cap"
LIMIT_SYMBOL = "symbol_cap"
LIMIT_STRATEGY = "strategy_cap"
LIMIT_STRATEGY_ALLOCATION = "strategy_allocation_cap"
LIMIT_SECTOR = "sector_cap"
LIMIT_CONCURRENT_POSITIONS = "concurrent_positions_cap"
LIMIT_DAILY_LOSS = "daily_loss_cap"
LIMIT_WEEKLY_LOSS = "weekly_loss_cap"
LIMIT_MONTHLY_DRAWDOWN = "monthly_drawdown_cap"
LIMIT_CORRELATED_STRATEGY = "correlated_strategy_cap"
LIMIT_MIN_NOTIONAL = "min_notional"
LIMIT_DAILY_TURNOVER = "daily_turnover_cap"


@dataclass
class PortfolioRiskLimits:
    max_total_gross_exposure_pct: float = 1.00
    max_total_net_exposure_pct: float = 0.80
    max_exposure_per_symbol_pct: float = 0.15
    max_exposure_per_strategy_pct: float = 0.25
    max_exposure_per_sector_pct: float | None = None
    max_concurrent_positions: int = 30
    max_daily_portfolio_loss_pct: float = 0.03
    max_weekly_portfolio_loss_pct: float = 0.06
    max_monthly_drawdown_pct: float = 0.15
    max_correlated_strategy_exposure_pct: float | None = None
    min_order_notional: float = 100.0
    max_daily_turnover_pct: float = 1.00   # sum(|traded notional|) / equity, per trading day

    @classmethod
    def from_dict(cls, d: dict) -> "PortfolioRiskLimits":
        if not d:
            return cls()
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid and v is not None})

    def to_dict(self) -> dict:
        return {
            "max_total_gross_exposure_pct": self.max_total_gross_exposure_pct,
            "max_total_net_exposure_pct": self.max_total_net_exposure_pct,
            "max_exposure_per_symbol_pct": self.max_exposure_per_symbol_pct,
            "max_exposure_per_strategy_pct": self.max_exposure_per_strategy_pct,
            "max_exposure_per_sector_pct": self.max_exposure_per_sector_pct,
            "max_concurrent_positions": self.max_concurrent_positions,
            "max_daily_portfolio_loss_pct": self.max_daily_portfolio_loss_pct,
            "max_weekly_portfolio_loss_pct": self.max_weekly_portfolio_loss_pct,
            "max_monthly_drawdown_pct": self.max_monthly_drawdown_pct,
            "max_correlated_strategy_exposure_pct": self.max_correlated_strategy_exposure_pct,
            "min_order_notional": self.min_order_notional,
            "max_daily_turnover_pct": self.max_daily_turnover_pct,
        }


class PortfolioRiskChecker:
    """Pre-order check against an already-computed per-strategy allocation cap."""

    @staticmethod
    def check_preorder(strategy_id: str, requested_notional: float, allocation: dict) -> tuple[bool, str, str]:
        if not allocation or allocation.get("hard_zero") or allocation.get("recommended_capital", 0) <= 0:
            reason = (allocation or {}).get("hard_zero_reason") or "zero portfolio allocation"
            return False, "zero_allocation", reason
        cap = float(allocation.get("max_position_notional", 0))
        if requested_notional > cap + 1e-9:
            return False, LIMIT_STRATEGY_ALLOCATION, (
                f"requested notional {requested_notional:.2f} exceeds allocation cap {cap:.2f}"
            )
        return True, "", ""


class ExposureTracker:
    """
    In-memory, process-local running-exposure ledger for one pipeline run's
    order-submission loop. Seeded from the latest known equity/exposure state
    so a mid-day manual rerun doesn't silently reset headroom to zero.

    Not persisted across process restarts by design: if the runner crashes
    mid-loop, a lost reservation for an order that never got persisted is
    conservative (it just means the next run starts with a clean, slightly
    smaller estimate of remaining headroom), never unsafe.
    """

    def __init__(
        self,
        limits: PortfolioRiskLimits,
        starting_equity: float,
        opening_gross_by_symbol: dict[str, float] | None = None,
        opening_gross_by_strategy: dict[str, float] | None = None,
        opening_gross_total: float = 0.0,
        opening_net_total: float = 0.0,
        opening_positions_count: int = 0,
    ) -> None:
        self.limits = limits
        self.equity = max(starting_equity, 1e-9)
        self.gross_by_symbol = dict(opening_gross_by_symbol or {})
        self.gross_by_strategy = dict(opening_gross_by_strategy or {})
        self.gross_total = opening_gross_total
        self.net_total = opening_net_total
        self.positions_count = opening_positions_count

    def check_and_reserve(
        self,
        strategy_id: str,
        symbol: str,
        order_side: str,
        quantity: float,
        price: float,
        strategy_caps: dict | None = None,
    ) -> tuple[bool, str, str]:
        notional = abs(float(quantity) * float(price))
        if notional <= 0:
            return False, LIMIT_MIN_NOTIONAL, "zero notional order"
        if notional < self.limits.min_order_notional:
            return False, LIMIT_MIN_NOTIONAL, (
                f"order notional {notional:.2f} below minimum {self.limits.min_order_notional:.2f}"
            )

        is_new_symbol = symbol not in self.gross_by_symbol or self.gross_by_symbol.get(symbol, 0) <= 0

        symbol_after = self.gross_by_symbol.get(symbol, 0.0) + notional
        symbol_cap = self.limits.max_exposure_per_symbol_pct * self.equity
        if symbol_after > symbol_cap + 1e-9:
            return False, LIMIT_SYMBOL, f"symbol exposure {symbol_after:.2f} would exceed cap {symbol_cap:.2f}"

        strategy_after = self.gross_by_strategy.get(strategy_id, 0.0) + notional
        strategy_cap = self.limits.max_exposure_per_strategy_pct * self.equity
        if strategy_caps and strategy_caps.get("max_daily_order_notional"):
            strategy_cap = min(strategy_cap, float(strategy_caps["max_daily_order_notional"]))
        if strategy_after > strategy_cap + 1e-9:
            return False, LIMIT_STRATEGY, f"strategy exposure {strategy_after:.2f} would exceed cap {strategy_cap:.2f}"

        gross_after = self.gross_total + notional
        gross_cap = self.limits.max_total_gross_exposure_pct * self.equity
        if gross_after > gross_cap + 1e-9:
            return False, LIMIT_GROSS_EXPOSURE, f"gross exposure {gross_after:.2f} would exceed cap {gross_cap:.2f}"

        signed = notional if order_side == "buy" else -notional
        net_after = self.net_total + signed
        net_cap = self.limits.max_total_net_exposure_pct * self.equity
        if abs(net_after) > net_cap + 1e-9:
            return False, LIMIT_NET_EXPOSURE, f"net exposure {net_after:.2f} would exceed cap {net_cap:.2f}"

        positions_after = self.positions_count + (1 if is_new_symbol and order_side == "buy" else 0)
        if positions_after > self.limits.max_concurrent_positions:
            return False, LIMIT_CONCURRENT_POSITIONS, (
                f"concurrent positions {positions_after} would exceed cap {self.limits.max_concurrent_positions}"
            )

        # Approved — reserve.
        self.gross_by_symbol[symbol] = symbol_after
        self.gross_by_strategy[strategy_id] = strategy_after
        self.gross_total = gross_after
        self.net_total = net_after
        self.positions_count = positions_after
        return True, "", ""

    def release(self, strategy_id: str, symbol: str, order_side: str, quantity: float, price: float) -> None:
        """Roll back a reservation after a downstream (broker-level) rejection."""
        notional = abs(float(quantity) * float(price))
        self.gross_by_symbol[symbol] = max(0.0, self.gross_by_symbol.get(symbol, 0.0) - notional)
        self.gross_by_strategy[strategy_id] = max(0.0, self.gross_by_strategy.get(strategy_id, 0.0) - notional)
        self.gross_total = max(0.0, self.gross_total - notional)
        signed = notional if order_side == "buy" else -notional
        self.net_total -= signed
        if self.gross_by_symbol.get(symbol, 0.0) <= 0 and order_side == "buy":
            self.positions_count = max(0, self.positions_count - 1)

    def snapshot(self) -> dict:
        return {
            "gross_exposure": self.gross_total,
            "net_exposure": self.net_total,
            "positions_count": self.positions_count,
            "gross_exposure_pct": (self.gross_total / self.equity) if self.equity else 0.0,
            "net_exposure_pct": (self.net_total / self.equity) if self.equity else 0.0,
        }


def check_portfolio_circuit_breaker(limits: PortfolioRiskLimits) -> tuple[bool, str]:
    """
    Checks realized+unrealized PnL over the trailing day/week/month against
    the configured loss caps, using portfolio_equity_snapshots. Returns
    (halted, limit_type). Conservative: with no equity history at all, does
    not halt (there is nothing to measure a loss against yet — day-1 case).
    """
    snapshots = database.get_portfolio_equity_snapshots(limit=90)
    if not snapshots:
        return False, ""

    latest = snapshots[-1]
    latest_equity = float(latest.get("equity", 0) or 0)
    if latest_equity <= 0:
        return False, ""

    # Offsets are relative to the latest snapshot's own trading_date, not
    # wall-clock "now" — the pipeline may not have run today (weekends,
    # skipped days), and tests seed historical dates directly.
    try:
        latest_dt = datetime.fromisoformat(latest.get("trading_date", ""))
    except ValueError:
        latest_dt = now_syd()

    def _equity_n_days_ago(n: int) -> float | None:
        cutoff = (latest_dt - timedelta(days=n)).date().isoformat()
        candidates = [s for s in snapshots if s.get("trading_date", "") <= cutoff]
        if not candidates:
            return None
        return float(candidates[-1].get("equity", 0) or 0)

    daily_ref = _equity_n_days_ago(1)
    if daily_ref and daily_ref > 0:
        daily_loss_pct = (daily_ref - latest_equity) / daily_ref
        if daily_loss_pct > limits.max_daily_portfolio_loss_pct:
            return True, LIMIT_DAILY_LOSS

    weekly_ref = _equity_n_days_ago(7)
    if weekly_ref and weekly_ref > 0:
        weekly_loss_pct = (weekly_ref - latest_equity) / weekly_ref
        if weekly_loss_pct > limits.max_weekly_portfolio_loss_pct:
            return True, LIMIT_WEEKLY_LOSS

    peak_equity = max((float(s.get("equity", 0) or 0) for s in snapshots), default=latest_equity)
    if peak_equity > 0:
        drawdown = (peak_equity - latest_equity) / peak_equity
        if drawdown > limits.max_monthly_drawdown_pct:
            return True, LIMIT_MONTHLY_DRAWDOWN

    today = latest.get("trading_date", "")
    if today:
        from .ledger import ENTRY_FILL
        fills_today = database.get_portfolio_ledger_entries(
            entry_type=ENTRY_FILL, start_date=today, end_date=today, limit=10_000,
        )
        turnover_notional = sum(abs(float(f.get("quantity", 0)) * float(f.get("price", 0))) for f in fills_today)
        turnover_pct = turnover_notional / latest_equity
        if turnover_pct > limits.max_daily_turnover_pct:
            return True, LIMIT_DAILY_TURNOVER

    return False, ""
