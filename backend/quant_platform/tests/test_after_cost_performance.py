"""Tests for the after-cost performance engine (Phase 4.9)."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.core import database
from quant_platform.core.timeutils import now_syd, today_syd
from quant_platform.execution.costs import CostConfig
from quant_platform.analytics.after_cost_performance import (
    NormalizedTrade,
    SOURCE_INTERNAL_PAPER,
    SOURCE_SHADOW,
    _build_result,
    _fifo_round_trips,
    compute_after_cost_performance,
)


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "test_after_cost.db"
    database.init(str(db_path))
    yield database


def _insert_candidate(db, universe: str = "FAANG") -> str:
    cid = str(uuid.uuid4())
    import sqlite3
    conn = sqlite3.connect(db._DB_PATH)
    conn.execute(
        """INSERT INTO strategy_candidates
           (id, run_id, name, universe, factors, rules, template, status,
            filter_passed, dry_run, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
        (cid, str(uuid.uuid4()), "Strat", universe, "[]", "{}", "t", "PASSED_BACKTEST", 1, 0),
    )
    conn.commit()
    conn.close()
    return cid


def _paper_trade(session_id: str, entry_price: float, exit_price: float, qty: float = 10.0) -> None:
    database.save_paper_trade({
        "id": str(uuid.uuid4()), "session_id": session_id, "symbol": "AAPL", "side": "SELL",
        "quantity": qty, "entry_price": entry_price, "exit_price": exit_price,
        "entry_time": "2024-01-01T00:00:00", "exit_time": "2024-01-05T00:00:00",
        "gross_pnl": (exit_price - entry_price) * qty, "net_pnl": (exit_price - entry_price) * qty,
        "fee": 0.0, "slippage": 0.0, "return_pct": 0.0, "holding_days": 4,
        "exit_reason": "signal", "created_at": now_syd().isoformat(),
    })


def _paper_order(session_id: str, status: str) -> None:
    database.save_paper_order({
        "id": str(uuid.uuid4()), "session_id": session_id, "signal_id": None, "symbol": "AAPL",
        "side": "BUY", "order_type": "MARKET", "quantity": 10, "requested_price": 100.0,
        "filled_price": 100.0 if status == "FILLED" else None, "status": status,
        "reject_reason": "" if status == "FILLED" else "insufficient cash",
        "simulated_fee": 0.0, "simulated_slippage": 0.0,
        "created_at": now_syd().isoformat(), "filled_at": None,
    })


# ── FIFO round-trip reconstruction ──────────────────────────────────────────

class TestFifoRoundTrips:
    def test_pairs_buy_then_sell_into_one_trade(self):
        fills = [
            {"symbol": "AAPL", "side": "buy", "quantity": 10, "price": 100.0, "date": "2024-01-01"},
            {"symbol": "AAPL", "side": "sell", "quantity": 10, "price": 105.0, "date": "2024-01-05"},
        ]
        trades = _fifo_round_trips(fills)
        assert len(trades) == 1
        assert trades[0].entry_price == 100.0
        assert trades[0].exit_price == 105.0
        assert trades[0].quantity == 10

    def test_partial_fill_matching_splits_correctly(self):
        fills = [
            {"symbol": "AAPL", "side": "buy", "quantity": 10, "price": 100.0, "date": "2024-01-01"},
            {"symbol": "AAPL", "side": "buy", "quantity": 5, "price": 110.0, "date": "2024-01-02"},
            {"symbol": "AAPL", "side": "sell", "quantity": 12, "price": 120.0, "date": "2024-01-10"},
        ]
        trades = _fifo_round_trips(fills)
        # FIFO: first 10 shares matched against the $100 lot, remaining 2 against the $110 lot
        assert len(trades) == 2
        assert trades[0].quantity == 10 and trades[0].entry_price == 100.0
        assert trades[1].quantity == 2 and trades[1].entry_price == 110.0

    def test_unmatched_open_lot_is_ignored(self):
        fills = [{"symbol": "AAPL", "side": "buy", "quantity": 10, "price": 100.0, "date": "2024-01-01"}]
        assert _fifo_round_trips(fills) == []


# ── Cost model correctness ──────────────────────────────────────────────────

class TestCostReducesGrossPnl:
    def test_costs_reduce_gross_pnl_correctly(self):
        trades = [NormalizedTrade("AAPL", 10, 100.0, 110.0, "2024-01-01", "2024-01-05")]
        cfg = CostConfig(commission_bps=10, spread_bps=5, slippage_bps=5)
        result = _build_result("sid", SOURCE_INTERNAL_PAPER, trades, None, None, [], cfg, 100_000.0)

        assert result.gross_pnl == pytest.approx(100.0)  # (110-100)*10
        assert result.total_cost > 0
        assert result.net_pnl_after_costs == pytest.approx(result.gross_pnl - result.total_cost)
        assert result.net_pnl_after_costs < result.gross_pnl

    def test_gross_profitable_strategy_can_become_net_unprofitable(self):
        # Tiny 5bp-per-leg edge, costs of 20bps/leg — must flip net-negative.
        trades = [
            NormalizedTrade("AAPL", 100, 100.0, 100.05, f"2024-01-{d:02d}", f"2024-01-{d+1:02d}")
            for d in range(1, 20, 2)
        ]
        cfg = CostConfig(commission_bps=10, spread_bps=5, slippage_bps=5)
        result = _build_result("sid", SOURCE_INTERNAL_PAPER, trades, None, None, [], cfg, 100_000.0)

        assert result.gross_pnl > 0
        assert result.net_pnl_after_costs < 0
        assert result.gross_return > result.net_return_after_costs

    def test_breakeven_and_edge_bps_are_consistent(self):
        trades = [NormalizedTrade("AAPL", 10, 100.0, 101.0, "2024-01-01", "2024-01-02")]
        cfg = CostConfig()
        result = _build_result("sid", SOURCE_INTERNAL_PAPER, trades, None, None, [], cfg, 100_000.0)
        # edge_after_cost_bps should equal net_pnl / total_notional * 10000
        expected_edge = result.net_pnl_after_costs / (trades[0].notional) * 10_000
        assert result.edge_after_cost_bps == pytest.approx(expected_edge, rel=1e-6)
        assert result.breakeven_slippage_bps >= 0


# ── Data-source priority + insufficient-data fallback ───────────────────────

class TestDataSourcePriority:
    def test_missing_ibkr_and_shadow_falls_back_to_internal_paper_simulated_model(self, db):
        cid = _insert_candidate(db)
        session = db.create_paper_session(cid, initial_cash=100_000.0)
        for _ in range(6):
            _paper_trade(session["id"], entry_price=100.0, exit_price=103.0)

        result = compute_after_cost_performance(cid, min_trades=5)

        assert result.source_data_type == SOURCE_INTERNAL_PAPER
        assert result.insufficient_data is False
        assert result.trade_count == 6

    def test_insufficient_trades_across_all_sources_is_flagged_not_a_pass(self, db):
        cid = _insert_candidate(db)
        session = db.create_paper_session(cid, initial_cash=100_000.0)
        _paper_trade(session["id"], entry_price=100.0, exit_price=101.0)  # only 1 trade

        result = compute_after_cost_performance(cid, min_trades=5)

        assert result.insufficient_data is True
        assert result.trade_count == 1

    def test_unknown_strategy_id_is_safe_and_insufficient(self, db):
        result = compute_after_cost_performance("does-not-exist")
        assert result.insufficient_data is True
        assert result.trade_count == 0


# ── Fill rate / rejected order rate ──────────────────────────────────────────

class TestFillAndRejectionRates:
    def test_fill_rate_and_rejected_rate_from_internal_paper_orders(self, db):
        cid = _insert_candidate(db)
        session = db.create_paper_session(cid, initial_cash=100_000.0)
        for _ in range(6):
            _paper_trade(session["id"], entry_price=100.0, exit_price=102.0)
        for _ in range(8):
            _paper_order(session["id"], status="FILLED")
        for _ in range(2):
            _paper_order(session["id"], status="REJECTED")

        result = compute_after_cost_performance(cid, min_trades=5)

        assert result.fill_rate == pytest.approx(8 / 10)
        assert result.rejected_order_rate == pytest.approx(2 / 10)

    def test_no_orders_yields_none_rates_not_zero(self, db):
        cid = _insert_candidate(db)
        session = db.create_paper_session(cid, initial_cash=100_000.0)
        for _ in range(6):
            _paper_trade(session["id"], entry_price=100.0, exit_price=101.0)

        result = compute_after_cost_performance(cid, min_trades=5)
        assert result.fill_rate is None
        assert result.rejected_order_rate is None
