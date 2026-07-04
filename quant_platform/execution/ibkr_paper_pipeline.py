"""
IBKR paper-account trading — strategy-aware operational layer (Phase 4.8).

This module holds the business logic behind the 6 autonomous-pipeline steps
that take a strategy from internal shadow trading to real (simulated-fill)
orders in the IBKR **paper** account:

  ibkr_paper_eligibility_check   -> check_eligibility()
  ibkr_paper_order_generation    -> generate_decisions()
  ibkr_paper_order_submission    -> submit_decision()
  ibkr_paper_sync                -> run_sync()             (also used standalone
                                                              by scripts/run_ibkr_paper_sync.py)
  ibkr_reconciliation            -> run_strategy_reconciliation()
  ibkr_paper_performance_gate    -> evaluate_performance_gate()

Safety invariants
──────────────────
- Every order submission goes through submit_decision(), which in turn calls
  ExecutionService.submit() — SafetyGuardrails is never bypassed.
- Only IBKRPaperBrokerAdapter is ever instantiated here. IBKRLiveBrokerAdapter
  is never imported or referenced.
- Every decision (including rejections) is persisted to ibkr_paper_decisions
  *before* any submission attempt — nothing is silently dropped.
- Duplicate orders for the same (strategy_id, symbol, trading_date,
  signal_version) are blocked at the database layer (UNIQUE constraint on
  ibkr_paper_orders), not just in application logic — safe even if the EC2
  runner restarts mid-run.

Known limitation (documented, accepted for this PR)
─────────────────────────────────────────────────────
IBKR positions are account-wide, not tagged per strategy. This module assumes
at most one IB_PAPER_ELIGIBLE/IB_PAPER_ACTIVE strategy trades a given symbol
at a time (enforced in check_eligibility(), not just assumed) so that "this
strategy's IBKR position" == "the account's IBKR position in that symbol".
True multi-strategy-same-symbol netting would need a dedicated per-strategy
fills ledger and is out of scope here.
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any

from ..core import database
from ..core.timeutils import now_syd, now_syd_iso, today_syd, parse_syd
from ..strategy_discovery.definitions import UNIVERSES, StrategyStatus
from ..paper_trading.signal_evaluator import evaluate_signals
from .adapters import ExecutionService, IBKRPaperBrokerAdapter
from .brokers.base import OrderStatus
from .brokers.ibkr import ibkr_paper_trading_enabled
from .position_sizing import size_target_position
from .safety import SafetyConfig, kill_switch_active

logger = logging.getLogger(__name__)


# ── Thresholds ─────────────────────────────────────────────────────────────────

DEFAULT_IBKR_ELIGIBILITY_THRESHOLDS: dict = {
    "min_shadow_days":   10,
    "min_shadow_sharpe": 0.3,
}

DEFAULT_IBKR_PAPER_GATE_THRESHOLDS: dict = {
    "min_ibkr_paper_days":       10,
    "min_ibkr_paper_trades":     5,
    "min_clean_reconciliation_ratio": 0.9,   # clean_days / paper_days
    "max_order_error_count":     3,
}

_DEGRADED_LIFECYCLE_STATES = ("degraded", "watchlist", "paused", "retired")
_BLOCKED_CANDIDATE_STATUSES = (
    StrategyStatus.IB_PAPER_DEGRADED.value,
    StrategyStatus.IB_PAPER_PAUSED.value,
)


def _now() -> str:
    return now_syd_iso()


def _today() -> str:
    return today_syd().isoformat()


def _idempotency_key(strategy_id: str, trading_date: str, symbol: str, signal: str, signal_version: str) -> str:
    raw = f"{strategy_id}|{trading_date}|{symbol}|{signal}|{signal_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_market_hours(cfg: SafetyConfig | None = None) -> bool:
    cfg = cfg or SafetyConfig()
    if not cfg.market_hours_check:
        return True
    now = datetime.utcnow()
    if now.weekday() >= 5:
        return False

    def _hhmm(s: str) -> tuple[int, int]:
        h, m = s.split(":")
        return int(h), int(m)

    open_h, open_m = _hhmm(cfg.market_open_utc)
    close_h, close_m = _hhmm(cfg.market_close_utc)
    cur = (now.hour, now.minute)
    return (open_h, open_m) <= cur <= (close_h, close_m)


def _active_ibkr_symbols(exclude_strategy_id: str | None = None) -> set[str]:
    """Symbols already claimed by another IB_PAPER_ELIGIBLE/ACTIVE strategy today."""
    claimed: set[str] = set()
    for status in (StrategyStatus.IB_PAPER_ELIGIBLE.value, StrategyStatus.IB_PAPER_ACTIVE.value):
        for c in database.get_strategy_candidates(status=status, limit=500, exclude_dry_run=True):
            if c["id"] == exclude_strategy_id:
                continue
            claimed.update(UNIVERSES.get(c.get("universe", ""), []))
    return claimed


def _rejected_decision(strategy_id: str, trading_date: str, symbol: str, signal: str, status: str, reason: str) -> dict:
    idem_key = _idempotency_key(strategy_id, trading_date, symbol or "_none_", signal, "1")
    decision = {
        "strategy_id": strategy_id, "trading_date": trading_date, "symbol": symbol,
        "signal": signal, "signal_version": "1", "target_position": 0, "current_position": 0,
        "order_side": None, "quantity": 0, "estimated_price": 0, "risk_result": {},
        "status": status, "reason": reason, "idempotency_key": idem_key,
    }
    decision["id"] = database.save_ibkr_paper_decision(decision)
    return decision


# ── 1. Eligibility ──────────────────────────────────────────────────────────────

def check_eligibility(candidate: dict, thresholds: dict | None = None) -> tuple[bool, list[str]]:
    """
    A candidate is eligible for IBKR paper trading once its internal shadow
    session is healthy (lifecycle == 'shadow', not degraded/watchlist) and has
    run long enough, AND it does not conflict with the single-strategy-per-
    symbol assumption above.
    """
    t = {**DEFAULT_IBKR_ELIGIBILITY_THRESHOLDS, **(thresholds or {})}
    reasons: list[str] = []
    cid = candidate["id"]

    lc = database.get_lifecycle(cid)
    lifecycle_state = (lc or {}).get("status")
    if lifecycle_state != "shadow":
        reasons.append(f"lifecycle state is {lifecycle_state!r}, must be 'shadow'")

    shadow_sessions = database.get_shadow_sessions_for_strategy(cid, status="active")
    if not shadow_sessions:
        reasons.append("no active shadow session")
    else:
        from ..shadow.session import ShadowSessionManager
        sess = shadow_sessions[0]
        shadow_days = len(database.get_shadow_pnl_snapshots(sess["session_id"]))
        metrics = ShadowSessionManager().compute_metrics(sess["session_id"])
        sharpe = metrics.sharpe if metrics else 0.0
        if shadow_days < t["min_shadow_days"]:
            reasons.append(f"shadow_days {shadow_days} < min {t['min_shadow_days']}")
        if metrics and sharpe < t["min_shadow_sharpe"]:
            reasons.append(f"shadow_sharpe {sharpe:.2f} < min {t['min_shadow_sharpe']}")

    universe_symbols = set(UNIVERSES.get(candidate.get("universe", ""), []))
    conflicts = universe_symbols & _active_ibkr_symbols(exclude_strategy_id=cid)
    if conflicts:
        reasons.append(f"symbol(s) {sorted(conflicts)} already claimed by another active IBKR-paper strategy")

    return (len(reasons) == 0), reasons


# ── 2. Decision generation ──────────────────────────────────────────────────────

def generate_decisions(
    candidate: dict,
    adapter: IBKRPaperBrokerAdapter,
    trading_date: str | None = None,
    max_position_pct: float = 0.10,
    allocation: dict | None = None,
) -> list[dict]:
    """
    Generate (and persist) one decision record per symbol with an actionable
    signal today. Every rejection path also writes a decision record — nothing
    is silently skipped. Returns [] only when there is genuinely no signal.

    `allocation` is the per-strategy AllocationResult dict computed by the
    portfolio_allocation_and_risk_check pipeline stage (Phase 5.0), read from
    context by the caller. When None (legacy callers, tests, the config-
    disabled fallback path), sizing behaves exactly as before this phase —
    pure percent-of-equity, no portfolio-level cap.
    """
    trading_date = trading_date or _today()
    strategy_id = candidate["id"]
    status = candidate.get("status")
    lc = database.get_lifecycle(strategy_id)
    lifecycle_state = (lc or {}).get("status")

    if status in _BLOCKED_CANDIDATE_STATUSES or lifecycle_state in _DEGRADED_LIFECYCLE_STATES:
        return [_rejected_decision(
            strategy_id, trading_date, "", "n/a", "rejected_degraded",
            f"status={status} lifecycle={lifecycle_state}",
        )]

    if allocation is not None and (allocation.get("hard_zero") or allocation.get("recommended_capital", 0) <= 0):
        reason = allocation.get("hard_zero_reason") or "zero portfolio allocation"
        return [_rejected_decision(
            strategy_id, trading_date, "", "n/a", "rejected_zero_allocation", reason,
        )]

    if kill_switch_active():
        return [_rejected_decision(strategy_id, trading_date, "", "n/a", "rejected_kill_switch", "kill switch active")]

    if not _is_market_hours():
        return [_rejected_decision(strategy_id, trading_date, "", "n/a", "rejected_market_closed", "outside market hours")]

    try:
        health = adapter.health()
    except Exception as exc:
        return [_rejected_decision(strategy_id, trading_date, "", "n/a", "rejected_auth", str(exc))]
    if not health.get("authenticated"):
        return [_rejected_decision(strategy_id, trading_date, "", "n/a", "rejected_auth", "IBKR gateway not authenticated")]

    universe_symbols = UNIVERSES.get(candidate.get("universe", ""), [])
    open_positions: list[dict] = []
    for sym in universe_symbols:
        try:
            pos = adapter.get_position(sym)
        except Exception:
            pos = None
        if pos:
            open_positions.append({
                "symbol": sym, "quantity": pos.quantity,
                "avg_entry_price": pos.avg_cost, "status": "OPEN",
            })

    try:
        signals, current_prices, sim_date, fetch_failures = evaluate_signals(candidate, open_positions)
    except Exception as exc:
        logger.exception("[ibkr_paper] signal evaluation failed for %s", strategy_id)
        return [_rejected_decision(strategy_id, trading_date, "", "n/a", "rejected_signal_error", str(exc))]

    if not signals:
        return []

    try:
        account = adapter.get_account()
    except Exception as exc:
        return [_rejected_decision(strategy_id, trading_date, "", "n/a", "rejected_auth", str(exc))]

    pos_by_symbol = {p["symbol"]: p for p in open_positions}
    decisions: list[dict] = []

    for sig in signals:
        symbol = sig["symbol"]
        signal_type = sig["signal_type"]
        price = float(current_prices.get(symbol) or 0.0)

        if price <= 0:
            decisions.append(_rejected_decision(
                strategy_id, trading_date, symbol, signal_type,
                "rejected_unsupported_symbol", "no market data / unsupported symbol",
            ))
            continue

        current_pos = pos_by_symbol.get(symbol)
        current_qty = float(current_pos["quantity"]) if current_pos else 0.0

        if signal_type == "BUY":
            effective_pct = max_position_pct
            if allocation is not None and account.equity > 0:
                max_notional = float(allocation.get("max_position_notional", account.equity * max_position_pct))
                effective_pct = min(max_position_pct, max_notional / account.equity)
            target_qty = size_target_position(account.equity, price, effective_pct)
            order_side, quantity = "buy", max(0, target_qty - current_qty)
            if allocation is not None and target_qty <= 0 and current_qty <= 0:
                decisions.append(_rejected_decision(
                    strategy_id, trading_date, symbol, signal_type,
                    "rejected_allocation_too_small",
                    f"allocation cap too small for one share of {symbol} at price {price:.2f}",
                ))
                continue
        elif signal_type == "SELL":
            target_qty, order_side, quantity = 0, "sell", current_qty
        else:
            continue

        if quantity <= 0:
            continue

        idem_key = _idempotency_key(strategy_id, trading_date, symbol, signal_type, "1")
        risk_result = (
            {
                "stage": "preorder", "approved": True,
                "allocation_capital": allocation.get("recommended_capital"),
                "max_position_notional": allocation.get("max_position_notional"),
                "max_daily_order_notional": allocation.get("max_daily_order_notional"),
            }
            if allocation is not None else {}
        )
        decision = {
            "id": str(uuid.uuid4()), "strategy_id": strategy_id, "trading_date": trading_date,
            "symbol": symbol, "signal": signal_type, "signal_version": "1",
            "target_position": target_qty, "current_position": current_qty,
            "order_side": order_side, "quantity": quantity, "estimated_price": price,
            "risk_result": risk_result, "status": "generated", "reason": "", "idempotency_key": idem_key,
        }
        saved_id = database.save_ibkr_paper_decision(decision)
        decision["id"] = saved_id
        decisions.append(decision)

    return decisions


# ── 3. Order submission ─────────────────────────────────────────────────────────

def submit_decision(
    decision: dict,
    adapter: IBKRPaperBrokerAdapter,
    svc: ExecutionService,
    exposure_tracker: Any = None,
    strategy_caps: dict | None = None,
) -> dict:
    """
    Submit exactly one decision. Always routes through ExecutionService.submit().

    `exposure_tracker` (portfolio_risk.risk_limits.ExposureTracker), when
    provided, performs a last-mile cumulative portfolio-risk check *before*
    the order ever reaches ExecutionService/SafetyGuardrails — sequential
    decisions in the same submission loop that would collectively breach a
    portfolio-wide cap are rejected here even if each was individually fine
    at generation time. On a subsequent broker-level rejection, the
    reservation is released so it doesn't permanently consume headroom.
    """
    strategy_id, symbol = decision["strategy_id"], decision["symbol"]
    trading_date, signal_version = decision["trading_date"], decision.get("signal_version", "1")

    if decision.get("status") != "generated" or not decision.get("order_side"):
        return {"submitted": False, "reason": "not_actionable"}

    existing = database.get_ibkr_paper_order(strategy_id, symbol, trading_date, signal_version)
    if existing:
        return {"submitted": False, "reason": "duplicate_order_exists", "order_id": existing["id"]}

    if kill_switch_active():
        database.update_ibkr_paper_decision(decision["id"], status="rejected_kill_switch", reason="kill switch active")
        return {"submitted": False, "reason": "kill_switch_active"}

    if not ibkr_paper_trading_enabled():
        # Master switch: analysis/sync keep running, but no order may leave.
        database.update_ibkr_paper_decision(
            decision["id"], status="rejected_trading_disabled",
            reason="IBKR_PAPER_TRADING_ENABLED is not 'true'",
        )
        logger.warning(
            "[ibkr_paper] order submission disabled (IBKR_PAPER_TRADING_ENABLED != true) — "
            "decision %s for %s %s not sent", decision["id"], strategy_id, symbol,
        )
        return {"submitted": False, "reason": "trading_disabled"}

    try:
        health = adapter.health()
    except Exception as exc:
        database.update_ibkr_paper_decision(decision["id"], status="rejected_auth", reason=str(exc))
        return {"submitted": False, "reason": "gateway_unreachable"}
    if not health.get("authenticated"):
        database.update_ibkr_paper_decision(decision["id"], status="rejected_auth", reason="IBKR gateway not authenticated")
        return {"submitted": False, "reason": "not_authenticated"}

    account_id = getattr(adapter, "account_id", "") or ""
    if not account_id.upper().startswith("DU"):
        # Defense in depth: IBKRPaperBrokerAdapter.place_order() already refuses
        # non-DU accounts, but we must never even reach ExecutionService here.
        database.update_ibkr_paper_decision(
            decision["id"], status="rejected_account_safety", reason=f"non-paper account {account_id!r}",
        )
        return {"submitted": False, "reason": "account_not_paper"}

    if exposure_tracker is not None:
        approved, limit_type, detail = exposure_tracker.check_and_reserve(
            strategy_id, symbol, decision["order_side"], decision["quantity"], decision["estimated_price"],
            strategy_caps=strategy_caps,
        )
        if not approved:
            database.update_ibkr_paper_decision(decision["id"], status="rejected_portfolio_risk", reason=detail)
            return {"submitted": False, "reason": "portfolio_risk_rejected", "limit_type": limit_type, "detail": detail}

    result = svc.submit(
        symbol=symbol, side=decision["order_side"], quantity=decision["quantity"],
        price=decision["estimated_price"], strategy_id=strategy_id,
    )

    if not result.safety.approved or result.order.status == OrderStatus.REJECTED:
        if exposure_tracker is not None:
            exposure_tracker.release(
                strategy_id, symbol, decision["order_side"], decision["quantity"], decision["estimated_price"],
            )
        reason = result.safety.rejection_reason or result.order.notes or "rejected"
        database.update_ibkr_paper_decision(decision["id"], status="rejected_safety", reason=reason)
        return {"submitted": False, "reason": reason}

    order_row_id = database.save_ibkr_paper_order({
        "decision_id": decision["id"], "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal_version": signal_version,
        "broker_order_id": result.order.order_id, "local_order_id": str(uuid.uuid4()),
        "status": result.order.status.value, "raw_response": {"notes": result.order.notes or ""},
    })
    if order_row_id is None:
        # UNIQUE constraint fired at the DB layer — another process already
        # submitted this exact (strategy, symbol, date, signal_version).
        database.update_ibkr_paper_decision(decision["id"], status="submitted", reason="duplicate at DB layer")
        return {"submitted": False, "reason": "duplicate_order_exists"}

    database.update_ibkr_paper_decision(decision["id"], status="submitted")
    return {"submitted": True, "order_id": order_row_id, "broker_order_id": result.order.order_id}


# ── 4. Sync ──────────────────────────────────────────────────────────────────────

def run_sync(adapter: IBKRPaperBrokerAdapter) -> dict:
    """
    Safe to call as often as desired (every 1–5 min during market hours):
    read-only against IBKR, only ever refreshes local state, never places
    orders. Used both by the ibkr_paper_sync pipeline step and standalone by
    scripts/run_ibkr_paper_sync.py.
    """
    try:
        health = adapter.health()
    except Exception as exc:
        return {"synced": False, "reason": f"gateway_unreachable: {exc}"}
    if not health.get("authenticated"):
        return {"synced": False, "reason": "not_authenticated"}

    try:
        account = adapter.get_account()
        positions = adapter.get_all_positions()
        open_orders = adapter.get_open_orders()
    except Exception as exc:
        return {"synced": False, "reason": f"fetch_failed: {exc}"}

    database.save_ibkr_account_snapshot({
        "account_id": getattr(adapter, "account_id", ""),
        "equity": account.equity, "cash": account.cash,
        "positions": [
            {"symbol": p.symbol, "quantity": p.quantity, "market_value": p.market_value}
            for p in positions
        ],
        "open_orders_count": len(open_orders),
    })

    open_broker_ids = {o.order_id for o in open_orders}
    updated = 0
    for row in database.get_ibkr_paper_orders(status="submitted", limit=500):
        broker_id = row.get("broker_order_id")
        if not broker_id or broker_id in open_broker_ids:
            continue
        # No longer open on the gateway — the paper broker fills market orders
        # synchronously, so absence from open_orders means filled (or cancelled/
        # rejected, which would already have a terminal status from submission).
        database.update_ibkr_paper_order_status(row["id"], "filled")
        updated += 1

    return {
        "synced": True, "equity": account.equity, "cash": account.cash,
        "positions": len(positions), "open_orders": len(open_orders), "orders_updated": updated,
    }


# ── 5. Reconciliation ────────────────────────────────────────────────────────────

def run_strategy_reconciliation(strategy_id: str, adapter: IBKRPaperBrokerAdapter) -> dict:
    """
    Per-strategy position reconciliation, additive to (not a replacement for)
    execution/reconciliation.py's account-level ReconciliationService.

    Expected position is derived independently from our own filled
    ibkr_paper_orders/decisions — never from adapter.get_position() itself,
    which would trivially always match. Under the single-strategy-per-symbol
    assumption, actual position for a symbol this strategy trades is the
    account's IBKR position in that symbol.
    """
    candidate = database.get_strategy_candidate(strategy_id)
    if not candidate:
        return {"status": "skipped", "reason": "candidate not found"}

    orders = database.get_ibkr_paper_orders(strategy_id=strategy_id, status="filled", limit=1000)
    decisions = {d["id"]: d for d in database.get_ibkr_paper_decisions(strategy_id=strategy_id, limit=1000)}

    expected: dict[str, float] = {}
    for o in orders:
        dec = decisions.get(o["decision_id"])
        if not dec:
            continue
        sign = 1 if dec.get("order_side") == "buy" else -1 if dec.get("order_side") == "sell" else 0
        expected[dec["symbol"]] = expected.get(dec["symbol"], 0.0) + sign * float(dec.get("quantity", 0))

    run_id = str(uuid.uuid4())
    mismatches: list[dict] = []
    for symbol, exp_qty in expected.items():
        try:
            pos = adapter.get_position(symbol)
        except Exception as exc:
            mismatches.append({"symbol": symbol, "expected": exp_qty, "actual": None, "error": str(exc)})
            continue
        actual_qty = float(pos.quantity) if pos else 0.0
        if abs(exp_qty - actual_qty) > 1e-6:
            mismatches.append({"symbol": symbol, "expected": exp_qty, "actual": actual_qty})

    if mismatches:
        for m in mismatches:
            database.save_reconciliation_warning(
                run_id=run_id, warning_type="strategy_position_mismatch", severity="critical",
                symbol=m["symbol"], system_value=str(m["expected"]), ibkr_value=str(m.get("actual")),
                details=f"strategy {strategy_id}: expected {m['expected']}, IBKR reports {m.get('actual')}",
                strategy_id=strategy_id,
            )
        return {"status": "critical", "mismatches": mismatches, "run_id": run_id}

    return {"status": "ok", "mismatches": [], "run_id": run_id}


# ── 6. Performance gate ──────────────────────────────────────────────────────────

def evaluate_performance_gate(strategy_id: str, thresholds: dict | None = None) -> tuple[bool, list[str], dict]:
    """
    Computes ibkr_paper_days/trades/net_pnl/sharpe/max_drawdown from
    ibkr_paper_orders + ibkr_account_snapshots on demand (cheap — bounded by
    a single strategy's order history), reads ibkr_reconciliation_clean_days /
    ibkr_order_error_count from ibkr_paper_strategy_state (maintained
    incrementally by the reconciliation/submission steps), and upserts the
    freshly computed metrics back so the dashboard has one consistent source.

    Returns (qualifies, reasons, metrics).
    """
    t = {**DEFAULT_IBKR_PAPER_GATE_THRESHOLDS, **(thresholds or {})}
    state = database.get_ibkr_paper_strategy_state(strategy_id) or {}

    orders = database.get_ibkr_paper_orders(strategy_id=strategy_id, status="filled", limit=1000)
    decisions = {d["id"]: d for d in database.get_ibkr_paper_decisions(strategy_id=strategy_id, limit=1000)}

    trades = len(orders)
    first_order_at = min((o["submitted_at"] for o in orders), default=None)
    days = 0
    if first_order_at:
        try:
            days = (now_syd() - parse_syd(first_order_at)).days
        except ValueError:
            days = 0

    spent = received = 0.0
    symbol_qty: dict[str, float] = {}
    for o in orders:
        dec = decisions.get(o["decision_id"])
        if not dec:
            continue
        notional = float(dec.get("quantity", 0)) * float(dec.get("estimated_price", 0))
        if dec.get("order_side") == "buy":
            spent += notional
            symbol_qty[dec["symbol"]] = symbol_qty.get(dec["symbol"], 0.0) + float(dec.get("quantity", 0))
        elif dec.get("order_side") == "sell":
            received += notional
            symbol_qty[dec["symbol"]] = symbol_qty.get(dec["symbol"], 0.0) - float(dec.get("quantity", 0))

    latest_snapshot = database.get_latest_ibkr_account_snapshot()
    mkt_value_now = 0.0
    if latest_snapshot:
        positions = latest_snapshot.get("positions") or []
        by_symbol = {p["symbol"]: p for p in positions if isinstance(p, dict)}
        for sym, qty in symbol_qty.items():
            if qty > 0 and sym in by_symbol:
                mkt_value_now += float(by_symbol[sym].get("market_value", 0.0))

    net_pnl = received + mkt_value_now - spent

    snapshots = database.get_ibkr_account_snapshots(limit=500)
    equity_series = [float(s["equity"]) for s in reversed(snapshots) if s.get("equity") is not None]
    sharpe = 0.0
    max_drawdown = 0.0
    if len(equity_series) >= 3:
        import numpy as np
        rets = np.diff(equity_series) / np.maximum(np.array(equity_series[:-1]), 1e-9)
        if rets.std() > 1e-9:
            sharpe = float(rets.mean() / rets.std() * (252 ** 0.5))
        peak = np.maximum.accumulate(equity_series)
        dd = (np.array(equity_series) - peak) / np.maximum(peak, 1e-9)
        max_drawdown = float(abs(dd.min()))

    clean_days = int(state.get("ibkr_reconciliation_clean_days", 0))
    error_count = int(state.get("ibkr_order_error_count", 0))

    database.upsert_ibkr_paper_strategy_state(
        strategy_id,
        ibkr_paper_days=days, ibkr_paper_trades=trades, ibkr_paper_net_pnl=net_pnl,
        ibkr_paper_sharpe=sharpe, ibkr_paper_max_drawdown=max_drawdown,
    )

    reasons: list[str] = []
    if days < t["min_ibkr_paper_days"]:
        reasons.append(f"ibkr_paper_days {days} < min {t['min_ibkr_paper_days']}")
    if trades < t["min_ibkr_paper_trades"]:
        reasons.append(f"ibkr_paper_trades {trades} < min {t['min_ibkr_paper_trades']}")
    if days > 0 and (clean_days / max(days, 1)) < t["min_clean_reconciliation_ratio"]:
        reasons.append(f"reconciliation clean ratio {clean_days}/{days} < min {t['min_clean_reconciliation_ratio']}")
    if error_count > t["max_order_error_count"]:
        reasons.append(f"ibkr_order_error_count {error_count} > max {t['max_order_error_count']}")

    lc = database.get_lifecycle(strategy_id)
    if (lc or {}).get("status") in ("degraded", "watchlist"):
        reasons.append(f"lifecycle state is {(lc or {}).get('status')}")

    try:
        violations = database.count_recent_safety_violations(hours=24)
    except Exception:
        violations = 0
    if violations > 0:
        reasons.append(f"{violations} unresolved safety violation(s)")

    metrics = {
        "ibkr_paper_days": days, "ibkr_paper_trades": trades, "ibkr_paper_net_pnl": net_pnl,
        "ibkr_paper_sharpe": sharpe, "ibkr_paper_max_drawdown": max_drawdown,
        "ibkr_reconciliation_clean_days": clean_days, "ibkr_order_error_count": error_count,
    }
    return (len(reasons) == 0), reasons, metrics
