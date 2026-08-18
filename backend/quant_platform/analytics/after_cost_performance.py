"""
After-cost performance engine (Phase 4.9).

Answers one question: after realistic trading costs, does a strategy still
have a positive edge? Never overwrites gross metrics — AfterCostResult
carries gross_* and after-cost fields side by side, plus source_data_type so
callers/dashboard always know which data backed the numbers.

Data source priority (highest fidelity first)
───────────────────────────────────────────────
  1. IBKR_PAPER      — real (simulated-fill) broker orders in the IBKR paper
                        account. Actual per-fill prices aren't itemised by
                        ibkr_paper_pipeline today, so decision.estimated_price
                        is used as the fill-price proxy — still the closest
                        thing to a real broker fill this platform captures.
  2. SHADOW           — simulated fills against live market data
                        (execution/brokers/shadow.py), already includes
                        slippage in ShadowBroker's fill price.
  3. INTERNAL_PAPER   — fully simulated paper-trading engine
                        (paper_trading/execution_engine.py).

Regardless of source, every trade is re-costed through the same
TransactionCostEngine bps model (commission/spread/slippage/market-impact)
so gross-vs-net comparisons and breakeven/edge bps are computed consistently
across sources — the source's own embedded cost accounting is not reused,
only its fill prices/quantities/timestamps.

Round-trip trades are reconstructed via FIFO buy/sell matching per symbol
for the fill-event sources (IBKR paper, shadow); internal paper trading
already stores closed round-trip trades directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core import database
from ..core.timeutils import now_syd_iso
from ..execution.costs import CostConfig
from ..research.metrics import compute_metrics

SOURCE_IBKR_PAPER = "IBKR_PAPER"
SOURCE_SHADOW = "SHADOW"
SOURCE_INTERNAL_PAPER = "INTERNAL_PAPER"
SOURCE_NONE = "NONE"

DEFAULT_STARTING_CAPITAL = 100_000.0
DEFAULT_MIN_TRADES = 5

# Anchor for synthetic fallback dates when no trade exit date parses.
# Must be fixed (never wall-clock) so after-cost Sharpe is reproducible
# across reruns of identical inputs.
FALLBACK_DATE_ANCHOR = pd.Timestamp("2020-01-01")


# ── Normalized trade shape (source-agnostic) ────────────────────────────────

@dataclass
class NormalizedTrade:
    symbol: str
    quantity: float
    entry_price: float
    exit_price: float
    entry_date: str
    exit_date: str

    @property
    def notional(self) -> float:
        return abs(self.quantity) * (self.entry_price + self.exit_price)

    @property
    def gross_pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.quantity


@dataclass
class AfterCostResult:
    strategy_id: str
    source_data_type: str          # IBKR_PAPER / SHADOW / INTERNAL_PAPER / NONE
    trade_count: int = 0
    starting_capital: float = DEFAULT_STARTING_CAPITAL

    gross_return: float = 0.0
    gross_pnl: float = 0.0
    net_return_after_costs: float = 0.0
    net_pnl_after_costs: float = 0.0

    commission_cost: float = 0.0
    spread_cost: float = 0.0
    slippage_cost: float = 0.0
    estimated_borrow_cost: float = 0.0   # 0.0 today — platform is long-only
    estimated_fx_cost: float = 0.0       # 0.0 today — USD-only universes
    total_cost: float = 0.0
    total_cost_bps: float = 0.0
    average_cost_per_trade: float = 0.0
    average_slippage_bps: float = 0.0

    after_cost_sharpe: float = 0.0
    after_cost_sortino: float = 0.0
    after_cost_max_drawdown: float = 0.0
    after_cost_win_rate: float = 0.0
    after_cost_profit_factor: float = 0.0

    fill_rate: float | None = None
    rejected_order_rate: float | None = None

    breakeven_slippage_bps: float = 0.0
    edge_after_cost_bps: float = 0.0

    insufficient_data: bool = False
    notes: list[str] = field(default_factory=list)
    evaluated_at: str = field(default_factory=now_syd_iso)

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "source_data_type": self.source_data_type,
            "trade_count": self.trade_count,
            "starting_capital": self.starting_capital,
            "gross_return": round(self.gross_return, 6),
            "gross_pnl": round(self.gross_pnl, 2),
            "net_return_after_costs": round(self.net_return_after_costs, 6),
            "net_pnl_after_costs": round(self.net_pnl_after_costs, 2),
            "commission_cost": round(self.commission_cost, 2),
            "spread_cost": round(self.spread_cost, 2),
            "slippage_cost": round(self.slippage_cost, 2),
            "estimated_borrow_cost": round(self.estimated_borrow_cost, 2),
            "estimated_fx_cost": round(self.estimated_fx_cost, 2),
            "total_cost": round(self.total_cost, 2),
            "total_cost_bps": round(self.total_cost_bps, 2),
            "average_cost_per_trade": round(self.average_cost_per_trade, 2),
            "average_slippage_bps": round(self.average_slippage_bps, 2),
            "after_cost_sharpe": round(self.after_cost_sharpe, 3),
            "after_cost_sortino": round(self.after_cost_sortino, 3),
            "after_cost_max_drawdown": round(self.after_cost_max_drawdown, 4),
            "after_cost_win_rate": round(self.after_cost_win_rate, 4),
            "after_cost_profit_factor": round(self.after_cost_profit_factor, 3),
            "fill_rate": round(self.fill_rate, 4) if self.fill_rate is not None else None,
            "rejected_order_rate": round(self.rejected_order_rate, 4) if self.rejected_order_rate is not None else None,
            "breakeven_slippage_bps": round(self.breakeven_slippage_bps, 2),
            "edge_after_cost_bps": round(self.edge_after_cost_bps, 2),
            "insufficient_data": self.insufficient_data,
            "notes": self.notes,
            "evaluated_at": self.evaluated_at,
        }


# ── FIFO round-trip reconstruction ──────────────────────────────────────────

def _fifo_round_trips(fills: list[dict]) -> list[NormalizedTrade]:
    """
    Pair BUY fills against later SELL fills per symbol, FIFO, long-only.
    Expects each fill dict to have: symbol, side ("buy"/"sell"), quantity,
    price, date. Open (unmatched) lots at the end are ignored — only closed
    round trips count toward after-cost performance.
    """
    open_lots: dict[str, list[dict]] = {}
    trades: list[NormalizedTrade] = []

    for f in sorted(fills, key=lambda x: x.get("date") or ""):
        sym = f["symbol"]
        side = str(f.get("side", "")).lower()
        qty = float(f.get("quantity", 0) or 0)
        price = float(f.get("price", 0) or 0)
        date = f.get("date") or ""
        if qty <= 0 or price <= 0:
            continue

        if side == "buy":
            open_lots.setdefault(sym, []).append({"qty": qty, "price": price, "date": date})
        elif side == "sell":
            remaining = qty
            lots = open_lots.get(sym, [])
            while remaining > 1e-9 and lots:
                lot = lots[0]
                matched = min(lot["qty"], remaining)
                trades.append(NormalizedTrade(
                    symbol=sym, quantity=matched,
                    entry_price=lot["price"], exit_price=price,
                    entry_date=lot["date"], exit_date=date,
                ))
                lot["qty"] -= matched
                remaining -= matched
                if lot["qty"] <= 1e-9:
                    lots.pop(0)

    return trades


# ── Per-source loaders: (trades, fill_rate, rejected_order_rate, notes) ────

def _load_ibkr_trades(strategy_id: str) -> tuple[list[NormalizedTrade], float | None, float | None, list[str]]:
    decisions = {d["id"]: d for d in database.get_ibkr_paper_decisions(strategy_id=strategy_id, limit=2000)}
    orders = database.get_ibkr_paper_orders(strategy_id=strategy_id, limit=2000)

    fills: list[dict] = []
    for o in orders:
        if o.get("status") != "filled":
            continue
        dec = decisions.get(o.get("decision_id"))
        if not dec or not dec.get("order_side"):
            continue
        fills.append({
            "symbol": dec["symbol"], "side": dec["order_side"],
            "quantity": dec.get("quantity", 0), "price": dec.get("estimated_price", 0),
            "date": o.get("submitted_at") or dec.get("trading_date", ""),
        })

    fill_rate = len(orders) and sum(1 for o in orders if o.get("status") == "filled") / len(orders)
    total_decisions = len(decisions)
    rejected = sum(1 for d in decisions.values() if str(d.get("status", "")).startswith("rejected"))
    rejected_order_rate = (rejected / total_decisions) if total_decisions else None

    notes = ["IBKR paper fill prices are approximated from decision.estimated_price "
             "(per-order itemised fill price is not yet persisted)."]
    return _fifo_round_trips(fills), (fill_rate if orders else None), rejected_order_rate, notes


def _load_shadow_trades(strategy_id: str) -> tuple[list[NormalizedTrade], float | None, float | None, list[str]]:
    sessions = database.get_shadow_sessions_for_strategy(strategy_id)
    if not sessions:
        return [], None, None, []
    sessions.sort(key=lambda s: s.get("created_at") or "", reverse=True)
    session_id = sessions[0]["session_id"]

    raw_fills = database.get_shadow_fills(session_id)
    fills = [{
        "symbol": f["symbol"], "side": f.get("side", ""),
        "quantity": f.get("quantity", 0), "price": f.get("fill_price", 0),
        "date": f.get("filled_at", ""),
    } for f in raw_fills]

    orders = database.get_shadow_orders(session_id)
    fill_rate = (sum(1 for o in orders if o.get("status") == "FILLED") / len(orders)) if orders else None
    rejected_order_rate = (sum(1 for o in orders if o.get("status") == "REJECTED") / len(orders)) if orders else None

    return _fifo_round_trips(fills), fill_rate, rejected_order_rate, []


def _load_internal_paper_trades(strategy_id: str) -> tuple[list[NormalizedTrade], float | None, float | None, list[str]]:
    sessions = database.get_paper_sessions_for_candidate(strategy_id)
    if not sessions:
        return [], None, None, []
    sessions.sort(key=lambda s: s.get("started_at") or "", reverse=True)
    session_id = sessions[0]["id"]

    raw_trades = database.get_paper_trades(session_id, limit=2000)
    trades = [
        NormalizedTrade(
            symbol=t.get("symbol", ""), quantity=float(t.get("quantity", 0) or 0),
            entry_price=float(t.get("entry_price", 0) or 0), exit_price=float(t.get("exit_price", 0) or 0),
            entry_date=t.get("entry_time", "") or "", exit_date=t.get("exit_time", "") or "",
        )
        for t in raw_trades
        if float(t.get("quantity", 0) or 0) > 0 and float(t.get("entry_price", 0) or 0) > 0
    ]

    orders = database.get_paper_orders(session_id, limit=2000)
    fill_rate = (sum(1 for o in orders if o.get("status") == "FILLED") / len(orders)) if orders else None
    rejected_order_rate = (sum(1 for o in orders if o.get("status") == "REJECTED") / len(orders)) if orders else None

    return trades, fill_rate, rejected_order_rate, []


# ── Cost model (consistent across sources) ──────────────────────────────────

def _leg_cost_bps(cfg: CostConfig) -> float:
    """Commission + spread + fixed slippage bps, one-way (per leg)."""
    return cfg.commission_bps + cfg.spread_bps + cfg.slippage_bps


def _cost_trade(trade: NormalizedTrade, cfg: CostConfig) -> dict:
    """
    Realistic per-trade cost breakdown. Both legs (entry buy, exit sell) are
    charged commission+spread+slippage bps; borrow/funding are intentionally
    excluded (see AfterCostResult.estimated_borrow_cost docstring — the
    platform is long-only today, so a per-sell borrow fee would incorrectly
    charge every ordinary long-exit, not just genuine short positions).
    """
    entry_notional = trade.quantity * trade.entry_price
    exit_notional = trade.quantity * trade.exit_price
    bps = 1e-4

    commission = (entry_notional + exit_notional) * cfg.commission_bps * bps
    spread = (entry_notional + exit_notional) * cfg.spread_bps * bps
    slippage = (entry_notional + exit_notional) * cfg.slippage_bps * bps
    total = commission + spread + slippage

    return {
        "commission": commission, "spread": spread, "slippage": slippage,
        "total": total, "notional": entry_notional + exit_notional,
    }


# ── Main entrypoint ──────────────────────────────────────────────────────────

def compute_after_cost_performance(
    strategy_id: str,
    cost_config: CostConfig | dict | None = None,
    min_trades: int = DEFAULT_MIN_TRADES,
    starting_capital: float = DEFAULT_STARTING_CAPITAL,
) -> AfterCostResult:
    """
    Compute after-cost performance for one strategy, preferring the highest-
    fidelity data source that has at least `min_trades` closed round trips.
    Returns insufficient_data=True (never a fabricated pass) if no source
    clears the bar.
    """
    cfg = cost_config if isinstance(cost_config, CostConfig) else CostConfig(
        **{k: v for k, v in (cost_config or {}).items() if k in CostConfig.__dataclass_fields__}
    )

    candidates: list[tuple[str, list[NormalizedTrade], float | None, float | None, list[str]]] = []
    for source, loader in (
        (SOURCE_IBKR_PAPER, _load_ibkr_trades),
        (SOURCE_SHADOW, _load_shadow_trades),
        (SOURCE_INTERNAL_PAPER, _load_internal_paper_trades),
    ):
        trades, fill_rate, rejected_rate, notes = loader(strategy_id)
        candidates.append((source, trades, fill_rate, rejected_rate, notes))
        if len(trades) >= min_trades:
            return _build_result(
                strategy_id, source, trades, fill_rate, rejected_rate, notes,
                cfg, starting_capital,
            )

    # Nothing cleared min_trades — report against whichever source had the
    # most data (for visibility), but flag insufficient_data so callers never
    # treat this as a pass.
    best = max(candidates, key=lambda c: len(c[1]), default=(SOURCE_NONE, [], None, None, []))
    source, trades, fill_rate, rejected_rate, notes = best
    if not trades:
        notes = []
    result = _build_result(
        strategy_id, source if trades else SOURCE_NONE, trades, fill_rate, rejected_rate, notes,
        cfg, starting_capital,
    )
    result.insufficient_data = True
    result.notes.append(
        f"Only {len(trades)} closed round-trip trade(s) available (need >= {min_trades}); "
        "after-cost metrics are informational only, not a pass signal."
    )
    return result


def _build_result(
    strategy_id: str, source: str, trades: list[NormalizedTrade],
    fill_rate: float | None, rejected_rate: float | None, notes: list[str],
    cfg: CostConfig, starting_capital: float,
) -> AfterCostResult:
    result = AfterCostResult(
        strategy_id=strategy_id, source_data_type=source, trade_count=len(trades),
        starting_capital=starting_capital, fill_rate=fill_rate, rejected_order_rate=rejected_rate,
        notes=list(notes),
    )
    if not trades:
        return result

    gross_pnl = sum(t.gross_pnl for t in trades)
    total_notional = sum(t.notional for t in trades) or 1.0

    commission = spread = slippage = 0.0
    for t in trades:
        c = _cost_trade(t, cfg)
        commission += c["commission"]
        spread += c["spread"]
        slippage += c["slippage"]
    total_cost = commission + spread + slippage
    net_pnl = gross_pnl - total_cost

    result.gross_pnl = gross_pnl
    result.gross_return = gross_pnl / starting_capital
    result.net_pnl_after_costs = net_pnl
    result.net_return_after_costs = net_pnl / starting_capital
    result.commission_cost = commission
    result.spread_cost = spread
    result.slippage_cost = slippage
    result.total_cost = total_cost
    result.total_cost_bps = total_cost / total_notional * 10_000
    result.average_cost_per_trade = total_cost / len(trades)
    result.average_slippage_bps = slippage / total_notional * 10_000

    gross_edge_bps = gross_pnl / total_notional * 10_000
    non_slippage_cost_bps = (commission + spread) / total_notional * 10_000
    result.breakeven_slippage_bps = max(0.0, gross_edge_bps - non_slippage_cost_bps)
    result.edge_after_cost_bps = net_pnl / total_notional * 10_000

    # Synthetic equity curves (date-indexed) for Sharpe/Sortino/drawdown reuse
    # of research.metrics.compute_metrics — same methodology as backtesting.
    ordered = sorted(trades, key=lambda t: t.exit_date or "")
    dates = pd.Series(pd.to_datetime([t.exit_date for t in ordered], errors="coerce"))
    dates = dates.ffill().bfill()
    if dates.isna().any():
        dates = pd.Series(pd.date_range(end=FALLBACK_DATE_ANCHOR, periods=len(ordered)))
    dates = pd.DatetimeIndex(dates)

    net_pnls = []
    for t in ordered:
        c = _cost_trade(t, cfg)
        net_pnls.append(t.gross_pnl - c["total"])
    net_equity = pd.Series(
        starting_capital + np.cumsum(net_pnls), index=dates,
    )
    net_equity = pd.concat([pd.Series([starting_capital], index=[dates[0] - pd.Timedelta(days=1)]), net_equity])
    trade_dicts = [
        {"pnl": pnl, "entry_date": t.entry_date, "exit_date": t.exit_date}
        for t, pnl in zip(ordered, net_pnls)
    ]

    if len(net_equity) >= 2:
        m = compute_metrics(net_equity, trade_dicts)
        result.after_cost_sharpe = m.sharpe
        result.after_cost_sortino = m.sortino
        result.after_cost_max_drawdown = abs(m.max_drawdown)
        result.after_cost_win_rate = m.win_rate
        result.after_cost_profit_factor = m.profit_factor

    return result
