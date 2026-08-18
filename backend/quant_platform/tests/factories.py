"""Builders for DB state that several test modules were constructing by hand.

Each helper mirrors the row shape the production writers expect, so tests can
state the interesting parameters and stay out of the column lists.
"""
from __future__ import annotations

import sqlite3
import uuid

from quant_platform.core import database
from quant_platform.core.timeutils import today_syd
from quant_platform.execution import ibkr_paper_pipeline as pipe


def make_ibkr_decision(
    strategy_id: str | None = None,
    symbol: str = "AAPL",
    trading_date: str | None = None,
    quantity: float = 10,
    estimated_price: float = 100.0,
    order_side: str = "buy",
    signal_version: str = "1",
    status: str = "generated",
) -> dict:
    """Persist one ibkr_paper_decision and return it, id filled in.

    The idempotency key is derived the way the pipeline derives it, so two calls
    with the same (strategy, date, symbol, signal, version) collide exactly as
    they would in production.
    """
    strategy_id = strategy_id or str(uuid.uuid4())
    trading_date = trading_date or today_syd().isoformat()
    signal = "BUY" if order_side == "buy" else "SELL"
    decision = {
        "id": str(uuid.uuid4()), "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal": signal, "signal_version": signal_version,
        "target_position": quantity, "current_position": 0, "order_side": order_side,
        "quantity": quantity, "estimated_price": estimated_price, "risk_result": {},
        "status": status, "reason": "",
        "idempotency_key": pipe._idempotency_key(
            strategy_id, trading_date, symbol, signal, signal_version,
        ),
    }
    decision["id"] = database.save_ibkr_paper_decision(decision)
    return decision


def save_filled_ibkr_order(
    strategy_id: str,
    symbol: str,
    side: str,
    quantity: float,
    price: float,
    trading_date: str | None = None,
    signal_version: str = "1",
) -> tuple[str, str]:
    """Persist a decision plus a matching *filled* order; return (decision_id, order_id).

    Unlike make_ibkr_decision() the idempotency key is random, so repeated calls
    for one (strategy, date, symbol) produce distinct decisions rather than
    deduplicating — which is what fill-history tests need.
    """
    trading_date = trading_date or today_syd().isoformat()
    decision_id = database.save_ibkr_paper_decision({
        "strategy_id": strategy_id, "trading_date": trading_date, "symbol": symbol,
        "signal": "BUY" if side == "buy" else "SELL", "signal_version": signal_version,
        "target_position": quantity if side == "buy" else 0, "current_position": 0,
        "order_side": side, "quantity": quantity, "estimated_price": price,
        "risk_result": {}, "status": "submitted", "reason": "",
        "idempotency_key": str(uuid.uuid4()),
    })
    order_id = database.save_ibkr_paper_order({
        "decision_id": decision_id, "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal_version": signal_version,
        "broker_order_id": f"b-{uuid.uuid4()}", "local_order_id": str(uuid.uuid4()),
        "status": "filled", "raw_response": {},
    })
    return decision_id, order_id


def insert_strategy_candidate(
    *,
    name: str = "Strat",
    universe: str = "FAANG",
    status: str = "IB_PAPER_ACTIVE",
    template: str = "test_template",
    ranking_score: float | None = 1.0,
) -> str:
    """Insert a minimal strategy_candidates row and return its id.

    Written through a direct connection because there is no production writer
    that takes an arbitrary status — the pipeline transitions candidates rather
    than creating them in a terminal state.
    """
    cid = str(uuid.uuid4())
    columns = ["id", "run_id", "name", "universe", "factors", "rules", "template",
               "status", "filter_passed", "dry_run", "created_at"]
    values: list = [cid, str(uuid.uuid4()), name, universe, "[]", "{}", template, status, 1, 0]
    placeholders = ["?"] * len(values) + ["datetime('now')"]
    if ranking_score is not None:
        columns.append("ranking_score")
        placeholders.append("?")
        values.append(ranking_score)

    conn = sqlite3.connect(database._DB_PATH)
    conn.execute(
        f"INSERT INTO strategy_candidates ({', '.join(columns)}) "
        f"VALUES ({', '.join(placeholders)})",
        values,
    )
    conn.commit()
    conn.close()
    return cid
