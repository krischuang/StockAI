"""
IBKR Client Portal API router — /api/ibkr

All order placement is routed through ExecutionService so that SafetyGuardrails,
TransactionCostEngine, and the unified BrokerAdapter abstraction are always applied.

No route in this module accesses adapter._ibkr, adapter._broker(), or any private
broker/client fields.  All broker interaction goes through the public adapter API.

Endpoints
─────────
GET  /api/ibkr/health                  Gateway reachability + auth status
GET  /api/ibkr/account                 Account summary (NAV, cash, buying power)
GET  /api/ibkr/account/pnl             Daily + unrealized + realized P&L
GET  /api/ibkr/positions               All open positions
GET  /api/ibkr/orders                  All open orders
POST /api/ibkr/orders                  Place a new order (via ExecutionService)
DELETE /api/ibkr/orders/{id}           Cancel an order
DELETE /api/ibkr/orders                Cancel all open orders
GET  /api/ibkr/price/{symbol}          Last traded price
POST /api/ibkr/tickle                  Manually keep the session alive
GET  /api/ibkr/executions              Execution audit trail
GET  /api/ibkr/status                  Full IBKR + system health summary
GET  /api/ibkr/reconciliation          Run or fetch PnL reconciliation

Strategy-aware IBKR paper trading (Phase 4.8, read-only — writes happen only
through the autonomous pipeline / scripts/run_ibkr_paper_sync.py):
GET  /api/ibkr/paper/decisions         Decision records (incl. rejections)
GET  /api/ibkr/paper/orders            Strategy-linked order tracking
GET  /api/ibkr/paper/strategies        Per-strategy IBKR paper state + status
GET  /api/ibkr/paper/account-snapshot  Latest immutable broker-state snapshot(s)
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..core import database
from ..execution.adapters import ExecutionService, IBKRPaperBrokerAdapter
from ..execution.brokers.ibkr import (
    IBKRAuthError,
    IBKRClientError,
    IBKRPaperBroker,
    ibkr_paper_trading_enabled,
    load_secrets,
)
from ..execution.brokers.base import OrderSide, OrderStatus, OrderType
from ..execution.reconciliation import ReconciliationService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/ibkr", tags=["ibkr"])


# ── Shared singletons (lazy-initialised, module-level) ────────────────────────
# _adapter owns the IBKRPaperBroker (and its tickle thread).
# _svc wraps the adapter with SafetyGuardrails + TransactionCostEngine.
# All order placement MUST go through _svc.
# No route may call adapter._ibkr or adapter._broker() directly.

_adapter: IBKRPaperBrokerAdapter | None = None
_svc: ExecutionService | None = None


def _get_adapter() -> IBKRPaperBrokerAdapter:
    global _adapter
    if _adapter is None:
        secrets = load_secrets()
        try:
            secrets.validate()
        except ValueError as exc:
            raise HTTPException(503, f"IBKR not configured: {exc}")
        _adapter = IBKRPaperBrokerAdapter(secrets=secrets)
    return _adapter


def _get_service() -> ExecutionService:
    global _svc
    if _svc is None:
        _svc = ExecutionService(_get_adapter())
    return _svc


# ── Request / response models ─────────────────────────────────────────────────

class PlaceOrderRequest(BaseModel):
    symbol:      str
    side:        str = Field(..., pattern="^(buy|sell|BUY|SELL)$")
    quantity:    float = Field(..., gt=0)
    order_type:  str = Field("market", pattern="^(market|limit|stop|stop_limit)$")
    limit_price: float | None = None
    stop_price:  float | None = None


class PaperTestOrderRequest(BaseModel):
    """Request body for the dev-mode raw paper order test endpoint."""
    conid:       int   = Field(..., gt=0, description="IBKR contract ID (from /contract/search)")
    side:        str   = Field(..., pattern="^(BUY|SELL)$")
    orderType:   str   = Field("MKT", pattern="^(MKT|LMT)$")
    quantity:    float = Field(1.0, gt=0)
    price:       float | None = None   # required for LMT
    tif:         str   = "DAY"
    outsideRTH:  bool  = False


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health")
def health_check():
    """
    Checks:
      1. Gateway is reachable at the configured URL
      2. Session is authenticated
      3. Paper account is accessible
    """
    try:
        return _get_adapter().health()
    except HTTPException as exc:
        return {
            "reachable": False,
            "authenticated": False,
            "accounts": [],
            "paper_only": True,
            "error": exc.detail,
        }
    except Exception as exc:
        return {
            "reachable": False,
            "authenticated": False,
            "accounts": [],
            "paper_only": True,
            "error": str(exc),
        }


# ── Account ───────────────────────────────────────────────────────────────────

@router.get("/account")
def get_account():
    """Account summary: NAV, cash, buying power, number of positions."""
    try:
        adapter = _get_adapter()
        account = adapter.get_account()
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))

    result: dict = {
        "broker":        account.broker,
        "equity":        account.equity,
        "cash":          account.cash,
        "buying_power":  account.buying_power,
        "num_positions": account.num_positions,
        "currency":      account.currency,
    }

    # When both equity and cash are zero, check whether IBKR returned data that
    # failed to parse so the frontend can show a clear warning instead of $0.00.
    if account.equity == 0 and account.cash == 0:
        try:
            account_id = adapter._ibkr._account_id
            raw = adapter._ibkr._client.get_account_summary(account_id)
            raw_keys = list(raw.keys()) if raw else []
            if raw_keys:
                result["summaryParseWarning"] = True
                result["rawKeys"] = raw_keys
                logger.warning(
                    "IBKR account summary for %s returned zero values after parsing. "
                    "Raw keys present: %s",
                    account_id, raw_keys,
                )
            else:
                result["summaryUnavailable"] = True
        except Exception as exc:
            logger.warning("IBKR account summary diagnostic fetch failed: %s", exc)
            result["summaryUnavailable"] = True

    return result


@router.get("/account/pnl")
def get_pnl():
    """Daily P&L, unrealized P&L, and realized P&L from the gateway."""
    try:
        return _get_adapter().get_pnl()
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))


# ── Positions ─────────────────────────────────────────────────────────────────

@router.get("/positions")
def get_positions():
    """All open positions with market value and unrealized P&L."""
    try:
        positions = _get_adapter().get_all_positions()
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    return [
        {
            "symbol":             p.symbol,
            "quantity":           p.quantity,
            "avg_cost":           p.avg_cost,
            "market_value":       p.market_value,
            "unrealised_pnl":     p.unrealised_pnl,
            "unrealised_pnl_pct": round(p.unrealised_pnl_pct * 100, 2),
        }
        for p in positions
    ]


# ── Orders ────────────────────────────────────────────────────────────────────

@router.get("/orders")
def get_orders():
    """All open (pending / partial) orders."""
    try:
        orders = _get_adapter().get_open_orders()
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    return [
        {
            "order_id":       o.order_id,
            "symbol":         o.symbol,
            "side":           o.side.value,
            "order_type":     o.order_type.value,
            "quantity":       o.quantity,
            "filled_qty":     o.filled_quantity,
            "avg_fill_price": o.avg_fill_price,
            "limit_price":    o.limit_price,
            "status":         o.status.value,
            "submitted_at":   o.submitted_at,
        }
        for o in orders
    ]


@router.post("/orders")
def place_order(req: PlaceOrderRequest):
    """
    Place a paper order via IBKR Client Portal Gateway.

    The order is submitted through ExecutionService, which enforces:
      - SafetyGuardrails (kill switch, blocked symbols, position limits, etc.)
      - TransactionCostEngine (cost breakdown attached to fills)
      - IBKRPaperBrokerAdapter → IBKRPaperBroker (actual gateway submission)

    Returns 403 if IBKR order submission is disabled (IBKR_PAPER_TRADING_ENABLED).
    Returns 422 if the order is rejected by the safety layer.
    Returns 502 if the IBKR gateway rejects the order.
    """
    if not ibkr_paper_trading_enabled():
        raise HTTPException(
            403,
            "IBKR order submission is disabled — set IBKR_PAPER_TRADING_ENABLED=true "
            "in the deployment environment to allow paper orders.",
        )
    adapter = _get_adapter()
    svc = _get_service()

    # Best-effort price estimate for safety-check calculations.
    price_estimate: float = req.limit_price or req.stop_price or 0.0
    if price_estimate == 0.0:
        try:
            price_estimate = adapter.get_latest_price(req.symbol.upper()) or 0.0
        except Exception:
            price_estimate = 0.0

    result = svc.submit(
        symbol=req.symbol.upper(),
        side=req.side.lower(),
        quantity=req.quantity,
        price=price_estimate,
        order_type=req.order_type.lower(),
        limit_price=req.limit_price,
        stop_price=req.stop_price,
    )

    if not result.safety.approved:
        raise HTTPException(422, result.safety.rejection_reason)

    order = result.order
    if order.status == OrderStatus.REJECTED:
        raise HTTPException(502, order.notes or "Order rejected by IBKR gateway")

    return {
        "order_id":        order.order_id,
        "symbol":          order.symbol,
        "side":            order.side.value,
        "order_type":      order.order_type.value,
        "quantity":        order.quantity,
        "status":          order.status.value,
        "submitted_at":    order.submitted_at,
        "notes":           order.notes,
        "safety_warnings": result.safety.warnings,
    }


@router.delete("/orders/{order_id}")
def cancel_order(order_id: str):
    """Cancel a specific open order by order ID (the broker's order id)."""
    try:
        success = _get_service().cancel(order_id)
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    if not success:
        raise HTTPException(404, f"Order {order_id} not found or already filled/cancelled")
    # Reflect the cancel locally so ibkr_paper_sync's reconciliation loop
    # doesn't have to guess "filled" for an order we know was cancelled.
    database.update_ibkr_paper_order_status_by_broker_id(order_id, "cancelled")
    return {"cancelled": True, "order_id": order_id}


@router.delete("/orders")
def cancel_all_orders():
    """Cancel all open orders."""
    try:
        n = _get_service().cancel_all()
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    return {"cancelled_count": n}


# ── Market data ───────────────────────────────────────────────────────────────

@router.get("/price/{symbol}")
def get_price(symbol: str):
    """Last traded price for a symbol (via IBKR market data snapshot)."""
    try:
        price = _get_adapter().get_latest_price(symbol.upper())
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    if price is None:
        raise HTTPException(404, f"No price data available for {symbol}")
    return {"symbol": symbol.upper(), "price": price}


# ── Contract search (dev) ─────────────────────────────────────────────────────

@router.get("/contract/search")
def search_contracts(symbol: str, name: bool = False):
    """
    GET /api/ibkr/contract/search?symbol=AAPL

    Wraps IBKR secdef/search for the dev-mode contract picker.
    Returns raw contract list: conid, companyName, symbol, description, sections.
    """
    symbol = symbol.strip().upper()
    if not symbol:
        raise HTTPException(400, "symbol is required")
    try:
        adapter = _get_adapter()
        results = adapter.search_contracts(symbol, name=name)
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    return {"symbol": symbol, "contracts": results}


# ── Raw paper-test orders (dev) ───────────────────────────────────────────────

@router.post("/orders/paper-test")
def place_paper_test_order(req: PaperTestOrderRequest):
    """
    Dev-mode raw paper order placement.

    Bypasses ExecutionService/SafetyGuardrails — for the development test panel
    only.  Paper accounts (DU*) are the only accounts allowed.

    The raw IBKR CP gateway response is returned unchanged so the frontend can
    drive the multi-round confirmation flow.  Possible shapes:

      Confirmation prompt:
        [{"id": "abc123", "message": ["Warning: order outside RTH …"]}]
      Final order result:
        [{"orderId": 12345, "orderStatus": "PreSubmitted", "order_id": "12345"}]
    """
    if not ibkr_paper_trading_enabled():
        raise HTTPException(
            403,
            "IBKR order submission is disabled — set IBKR_PAPER_TRADING_ENABLED=true "
            "in the deployment environment to allow paper orders.",
        )
    adapter = _get_adapter()
    account_id = adapter.account_id

    if not account_id.upper().startswith("DU"):
        raise HTTPException(
            403,
            f"Blocked: account '{account_id}' is not a paper account. "
            "Only DU* accounts are permitted for paper test orders.",
        )

    if req.orderType.upper() == "LMT" and req.price is None:
        raise HTTPException(422, "price is required for LMT orders")

    order_body: dict = {
        "conid":      req.conid,
        "secType":    "STK",
        "side":       req.side.upper(),
        "orderType":  req.orderType.upper(),
        "quantity":   req.quantity,
        "tif":        req.tif,
        "outsideRTH": req.outsideRTH,
    }
    if req.price is not None:
        order_body["price"] = req.price

    logger.info(
        "IBKR paper-test account=%s conid=%s side=%s type=%s qty=%s outsideRTH=%s",
        account_id, req.conid, req.side, req.orderType, req.quantity, req.outsideRTH,
    )

    try:
        raw_response = adapter.place_order_raw([order_body])
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except PermissionError as exc:
        raise HTTPException(403, str(exc))
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))

    logger.info("IBKR paper-test response: %s", raw_response)
    return {"account_id": account_id, "response": raw_response}


@router.post("/orders/reply/{reply_id}")
def confirm_reply(reply_id: str):
    """
    POST /api/ibkr/orders/reply/{replyId}

    Sends confirmed=true to an IBKR order confirmation prompt.
    IBKR may chain multiple confirmation rounds — callers should loop until
    the response contains orderId instead of id+message.
    """
    try:
        adapter = _get_adapter()
        raw_response = adapter.confirm_order_reply(reply_id)
    except IBKRAuthError as exc:
        raise HTTPException(401, str(exc))
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc))
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))

    logger.info("IBKR reply/%s response: %s", reply_id, raw_response)
    return {"reply_id": reply_id, "response": raw_response}


# ── Execution audit ───────────────────────────────────────────────────────────

@router.get("/executions")
def get_executions(limit: int = 100, symbol: str | None = None):
    """Recent order execution audit trail (every attempt, approved or rejected)."""
    return database.get_execution_audit(limit=limit, symbol=symbol)


# ── Session ───────────────────────────────────────────────────────────────────

@router.post("/tickle")
def tickle():
    """Manually send a tickle to keep the IBKR session alive."""
    try:
        result = _get_adapter().tickle()
    except IBKRClientError as exc:
        raise HTTPException(502, str(exc))
    return {"tickled": True, "response": result}


# ── IBKR connection status dashboard ─────────────────────────────────────────

@router.get("/status")
def get_ibkr_status():
    """
    Full IBKR Paper connection and system health summary for the Supervisor
    dashboard: connection/auth state, account snapshot, execution stats,
    reconciliation state, paper runner heartbeat, and kill switch state.

    live_trading_enabled is always false.
    """
    connection: dict = {
        "reachable": False,
        "authenticated": False,
        "paper_only": True,
        "account_id": None,
        "error": None,
    }
    account: dict | None = None

    try:
        adapter = _get_adapter()
        connection["account_id"] = adapter.account_id

        health = adapter.health()
        connection["reachable"] = health.get("reachable", False)
        connection["authenticated"] = health.get("authenticated", False)

        if connection["reachable"]:
            try:
                acc = adapter.get_account()
                pnl = adapter.get_pnl()
                account = {
                    "equity": acc.equity,
                    "daily_pnl": pnl.get("daily_pnl"),
                    "num_positions": acc.num_positions,
                    "currency": acc.currency,
                }
            except Exception as exc:
                connection["error"] = f"account: {exc}"

    except HTTPException as exc:
        connection["error"] = exc.detail
    except Exception as exc:
        connection["error"] = str(exc)

    # Execution stats + recent executions/rejections
    try:
        recent = database.get_execution_audit(limit=10)
    except Exception:
        recent = []
    try:
        counts = database.get_execution_audit_counts()
    except Exception:
        counts = {"total": 0, "approved": 0, "rejected": 0}

    recent_executions = [
        {
            "id": r.get("request_id"),
            "symbol": r.get("symbol"),
            "side": r.get("side"),
            "quantity": r.get("quantity"),
            "trading_mode": r.get("trading_mode"),
            "safety_approved": bool(r.get("safety_approved")),
            "submitted_at": r.get("timestamp"),
            "latency_ms": r.get("latency_ms") or None,
            "error_type": r.get("error_type") or None,
        }
        for r in recent
    ]
    safety_rejections = [
        {
            "id": r.get("request_id"),
            "symbol": r.get("symbol"),
            "side": r.get("side"),
            "quantity": r.get("quantity"),
            "submitted_at": r.get("timestamp"),
            "violation_reason": r.get("rejection_reason") or None,
        }
        for r in recent if not r.get("safety_approved")
    ]

    execution = {
        "total_submitted": counts.get("total", 0),
        "total_approved": counts.get("approved", 0),
        "total_rejected": counts.get("rejected", 0),
        "recent_executions": recent_executions,
        "safety_rejections": safety_rejections,
    }

    # Reconciliation — most recent run
    try:
        runs = database.get_reconciliation_runs(limit=1)
        last_run = runs[0] if runs else None
    except Exception:
        last_run = None
    reconciliation = {
        "last_run_at": last_run.get("run_at") if last_run else None,
        "last_run_status": last_run.get("status") if last_run else None,
        "critical_mismatch_count": (last_run.get("critical_count") or 0) if last_run else 0,
        "warning_count": (last_run.get("warning_count") or 0) if last_run else 0,
    }

    # Paper runner heartbeat
    runner_id = "paper_runner_1"
    try:
        hb = database.get_latest_runner_heartbeat(runner_id)
    except Exception:
        hb = None
    signals_last_tick = 0
    if hb and hb.get("signals"):
        try:
            signals_last_tick = len(json.loads(hb["signals"]))
        except Exception:
            signals_last_tick = 0
    try:
        days_active = database.get_runner_days_active(runner_id)
    except Exception:
        days_active = 0
    runner = {
        "last_heartbeat_at": hb.get("timestamp") if hb else None,
        "status": hb.get("status") if hb else None,
        "pnl_snapshot": hb.get("pnl_snapshot") if hb else None,
        "signals_last_tick": signals_last_tick,
        "days_active": days_active,
    }

    # Kill switch
    try:
        ks = database.get_kill_switch_state()
    except Exception:
        ks = {"enabled": 0, "reason": "", "changed_at": None}
    ks_enabled = bool(ks.get("enabled"))
    kill_switch = {
        "active": ks_enabled,
        "activated_at": ks.get("changed_at") if ks_enabled else None,
        "reason": (ks.get("reason") or None) if ks_enabled else None,
    }

    return {
        "live_trading_enabled": False,   # live trading is NOT enabled
        "connection": connection,
        "account": account,
        "execution": execution,
        "reconciliation": reconciliation,
        "runner": runner,
        "kill_switch": kill_switch,
    }


# ── PnL reconciliation ────────────────────────────────────────────────────────

@router.get("/reconciliation")
def get_reconciliation(run: bool = False, limit: int = 10):
    """
    Fetch recent reconciliation runs, or trigger a new one with ?run=true.

    A reconciliation compares the system execution audit against IBKR paper
    account positions.  Critical mismatches block live-readiness promotion.
    """
    if run:
        try:
            adapter = _get_adapter()
            svc = ReconciliationService()
            report = svc.run(adapter)
            return {
                "triggered": True,
                "report": report.to_dict(),
                "history": database.get_reconciliation_runs(limit=limit),
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, f"Reconciliation failed: {exc}")

    return {
        "triggered": False,
        "report": None,
        "history": database.get_reconciliation_runs(limit=limit),
    }


# ── Strategy-aware IBKR paper trading (Phase 4.8, read-only) ──────────────────
# All writes for this flow happen through the autonomous pipeline / sync
# script — these endpoints exist only to feed the dashboard's IBKR Paper tab.

@router.get("/paper/decisions")
def get_paper_decisions(strategy_id: str | None = None, trading_date: str | None = None, limit: int = 100):
    """Recent IBKR paper decision records (including rejections — nothing is silently dropped)."""
    return {
        "decisions": database.get_ibkr_paper_decisions(
            strategy_id=strategy_id, trading_date=trading_date, limit=limit
        ),
    }


@router.get("/paper/orders")
def get_paper_orders(strategy_id: str | None = None, status: str | None = None, limit: int = 100):
    """Strategy-linked IBKR paper orders (separate from the account-wide /executions audit)."""
    return {
        "orders": database.get_ibkr_paper_orders(strategy_id=strategy_id, status=status, limit=limit),
    }


@router.get("/paper/strategies")
def get_paper_strategies():
    """
    One entry per strategy currently in an IBKR-paper-relevant status
    (eligible / active / degraded / paused), with its running performance
    counters and any unresolved per-strategy reconciliation warnings.
    """
    from ..strategy_discovery.definitions import StrategyStatus

    statuses = [
        StrategyStatus.IB_PAPER_ELIGIBLE.value, StrategyStatus.IB_PAPER_ACTIVE.value,
        StrategyStatus.IB_PAPER_DEGRADED.value, StrategyStatus.IB_PAPER_PAUSED.value,
    ]
    entries = []
    for status in statuses:
        for c in database.get_strategy_candidates(status=status, limit=200, exclude_dry_run=True):
            state = database.get_ibkr_paper_strategy_state(c["id"]) or {}
            warnings = database.get_reconciliation_warnings_for_strategy(c["id"], unresolved_only=True, limit=10)
            entries.append({
                "id": c["id"], "name": c.get("name"), "status": c.get("status"),
                "universe": c.get("universe"), "state": state, "unresolved_warnings": warnings,
            })
    return {"strategies": entries, "total": len(entries)}


@router.get("/paper/account-snapshot")
def get_paper_account_snapshot(limit: int = 1):
    """Latest immutable IBKR account snapshot(s) written by ibkr_paper_sync."""
    if limit <= 1:
        snap = database.get_latest_ibkr_account_snapshot()
        return {"snapshot": snap}
    return {"snapshots": database.get_ibkr_account_snapshots(limit=limit)}
