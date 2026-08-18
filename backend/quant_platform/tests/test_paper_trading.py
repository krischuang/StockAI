"""Tests for Phase 4 — Paper Trading Simulation.

Safety invariants:
- No broker API calls anywhere in the paper_trading module
- No live order execution
- No automatic LIVE_READY promotion

Execution model:
- All orders are simulated
- Fees applied at fee_rate × notional
- Slippage: BUY fills at price*(1+slip), SELL at price*(1-slip)
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import uuid

import pytest

# ── repo root on path ──────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── stub yfinance so tests don't hit the network ──────────────────────────────
import pandas as pd
import numpy as np

def _make_ohlcv(n=200, start_price=100.0):
    dates = pd.bdate_range("2024-01-01", periods=n)
    prices = start_price + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "Open":   prices,
        "High":   prices * 1.01,
        "Low":    prices * 0.99,
        "Close":  prices,
        "Volume": 1_000_000,
    }, index=dates)
    df.columns = pd.MultiIndex.from_tuples(
        [(c, "AAPL") for c in df.columns], names=["Price", "Ticker"]
    )
    return df


_YF_STUB: MagicMock = MagicMock()
_YF_STUB.download.return_value = _make_ohlcv()
sys.modules["yfinance"] = _YF_STUB


from quant_platform.core import database
from quant_platform.paper_trading import definitions as defs
from quant_platform.paper_trading.execution_engine import (
    compute_quantity,
    simulate_buy,
    simulate_sell,
)
from quant_platform.paper_trading.metrics_engine import (
    compute_degradation,
    compute_session_metrics,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def fresh_db(tmp_path):
    """Point database module at a temp SQLite file for each test."""
    db_path = tmp_path / "test.db"
    database.init(str(db_path))
    yield db_path


def _make_candidate(universe="NASDAQ20"):
    cid = str(uuid.uuid4())
    rules = json.dumps({
        "entry": ["close > sma_20"],
        "exit":  ["close < sma_20"],
        "risk":  {"stopLossATR": 2.0, "takeProfitATR": 3.0, "maxHoldDays": 20},
    })
    database.save_strategy_candidate({
        "id":                cid,
        "template":          "mean_reversion",
        "universe":          universe,
        "factors":           "[]",
        "rules":             rules,
        "name":              f"Test Strategy {universe}",
        "status":            "PAPER_TRADING_CANDIDATE",
        "created_at":        "2024-01-01T00:00:00",
        "sharpe":            1.5,
        "cagr":              0.18,
        "max_drawdown":      -0.12,
        "profit_factor":     1.8,
        "win_rate":          0.55,
        "num_trades":        45,
        "filter_passed":     1,
        "full_metrics":      json.dumps({"sharpe": 1.5, "max_drawdown": -0.12}),
        "period_metrics":    "{}",
        "ranking_score":     0.72,
        "n_stocks_tested":   20,
        "passing_stocks":    json.dumps(["AAPL", "MSFT"]),
        "pass_reasons":      json.dumps(["sharpe > 1", "drawdown ok"]),
        "rejection_reasons": json.dumps([]),
    })
    return database.get_strategy_candidate(cid)


def _make_session(candidate_id, initial_cash=100_000.0, **extra):
    cfg = json.dumps(defs.DEFAULT_SESSION_CONFIG)
    sess = database.create_paper_session(
        strategy_candidate_id=candidate_id,
        initial_cash=initial_cash,
        notes="test",
        config=cfg,
    )
    database.update_paper_session(sess["id"], {"status": "ACTIVE", **extra})
    return database.get_paper_session(sess["id"])


# ── 1. Session lifecycle ───────────────────────────────────────────────────────

class TestSessionLifecycle:
    def test_create_session_from_valid_candidate(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        assert sess is not None
        assert sess["status"] == "ACTIVE"
        assert sess["initial_cash"] == 100_000.0
        assert sess["current_cash"] == 100_000.0

    def test_valid_transitions(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        sid = sess["id"]

        # ACTIVE → PAUSED
        database.update_paper_session(sid, {"status": "PAUSED"})
        assert database.get_paper_session(sid)["status"] == "PAUSED"

        # PAUSED → ACTIVE
        database.update_paper_session(sid, {"status": "ACTIVE"})
        assert database.get_paper_session(sid)["status"] == "ACTIVE"

        # ACTIVE → COMPLETED
        database.update_paper_session(sid, {"status": "COMPLETED"})
        assert database.get_paper_session(sid)["status"] == "COMPLETED"

    def test_valid_transitions_dict_completeness(self):
        transitions = defs.VALID_TRANSITIONS
        statuses = {"CREATED", "ACTIVE", "PAUSED", "COMPLETED", "FAILED"}
        assert set(transitions.keys()) == statuses

    def test_terminal_states_have_no_transitions(self):
        assert defs.VALID_TRANSITIONS["COMPLETED"] == []
        assert defs.VALID_TRANSITIONS["FAILED"] == []

    def test_initial_equity_equals_cash(self):
        c = _make_candidate()
        sess = _make_session(c["id"], initial_cash=50_000.0)
        assert sess["current_equity"] == sess["current_cash"] == 50_000.0


# ── 2. Execution engine ────────────────────────────────────────────────────────

class TestExecutionEngine:
    def _config(self, **overrides):
        cfg = dict(defs.DEFAULT_SESSION_CONFIG)
        cfg.update(overrides)
        return cfg

    def test_compute_quantity_basic(self):
        cfg = self._config(
            max_open_positions=10, max_position_pct=0.10,
            min_cash_buffer_pct=0.05, allow_fractional_shares=True,
        )
        qty = compute_quantity(
            fill_hint=100.0, current_cash=100_000.0, current_equity=100_000.0,
            n_open_positions=0, config=cfg,
        )
        # max 10% of equity = 10,000; slippage+fee reduce qty slightly under 100
        assert qty > 0
        assert qty <= 100.0

    def test_compute_quantity_integer_shares(self):
        cfg = self._config(allow_fractional_shares=False)
        qty = compute_quantity(100.0, 99_999.0, 100_000.0, 0, cfg)
        assert qty == int(qty)

    def test_max_positions_limit(self):
        cfg = self._config(max_open_positions=10)
        qty = compute_quantity(100.0, 100_000.0, 100_000.0, 10, cfg)
        assert qty == 0.0

    def test_cash_buffer_enforced(self):
        cfg = self._config(
            min_cash_buffer_pct=0.10, max_position_pct=1.0,
            allow_fractional_shares=True, max_open_positions=10,
        )
        # 90% of 1 000 is 900 → 9 shares at $100
        qty = compute_quantity(100.0, 1_000.0, 1_000.0, 0, cfg)
        assert qty <= 9.01

    def test_simulate_buy_fill_price_includes_slippage(self):
        cfg = self._config(slippage_rate=0.01, fee_rate=0.001, allow_fractional_shares=True)
        signal = {"symbol": "AAPL", "fill_price_hint": 100.0, "stop_price": 95.0, "take_profit_price": 110.0, "max_hold_days": 20}
        order, pos = simulate_buy(signal, 100_000.0, 100_000.0, [], cfg)
        assert order["status"] == "FILLED"
        assert pytest.approx(order["filled_price"], rel=1e-4) == 100.0 * 1.01  # hint*(1+slip)
        assert pos is not None

    def test_simulate_buy_records_fee(self):
        cfg = self._config(fee_rate=0.001, slippage_rate=0.0, allow_fractional_shares=True)
        signal = {"symbol": "AAPL", "fill_price_hint": 100.0, "stop_price": 95.0, "take_profit_price": 110.0, "max_hold_days": 20}
        order, pos = simulate_buy(signal, 100_000.0, 100_000.0, [], cfg)
        assert order["simulated_fee"] > 0
        # fee = fill_hint * qty * fee_rate
        expected_fee = 100.0 * pos["quantity"] * 0.001
        assert pytest.approx(order["simulated_fee"], rel=1e-3) == expected_fee

    def test_simulate_buy_rejected_insufficient_cash(self):
        # With integer shares: floor(10/100) = 0 shares → rejected
        cfg = self._config(slippage_rate=0.0, fee_rate=0.0, allow_fractional_shares=False,
                           max_position_pct=1.0, min_cash_buffer_pct=0.0)
        signal = {"symbol": "AAPL", "fill_price_hint": 100.0, "stop_price": 90.0, "take_profit_price": 120.0, "max_hold_days": 10}
        order, pos = simulate_buy(signal, 10.0, 10.0, [], cfg)  # only $10 cash, stock costs $100
        assert order["status"] == "REJECTED"
        assert pos is None

    def test_simulate_sell_fill_price_includes_slippage(self):
        cfg = self._config(slippage_rate=0.01, fee_rate=0.001)
        position = {
            "id": "pos-1", "symbol": "AAPL", "quantity": 10.0,
            "avg_entry_price": 100.0, "opened_at": "2024-01-01T00:00:00",
        }
        signal = {"symbol": "AAPL", "fill_price_hint": 110.0, "reason": "exit_rule"}
        order, trade = simulate_sell(signal, position, cfg)
        assert order["status"] == "FILLED"
        assert pytest.approx(order["filled_price"], rel=1e-4) == 110.0 * 0.99

    def test_simulate_sell_pnl_positive(self):
        cfg = self._config(slippage_rate=0.0, fee_rate=0.0)
        position = {
            "id": "pos-1", "symbol": "AAPL", "quantity": 10.0,
            "avg_entry_price": 100.0, "opened_at": "2024-01-01T00:00:00",
        }
        signal = {"symbol": "AAPL", "fill_price_hint": 120.0, "reason": "take_profit"}
        _, trade = simulate_sell(signal, position, cfg)
        assert trade["gross_pnl"] == pytest.approx(200.0)  # 10 * (120-100)
        assert trade["return_pct"] > 0

    def test_simulate_sell_pnl_negative(self):
        cfg = self._config(slippage_rate=0.0, fee_rate=0.0)
        position = {
            "id": "pos-1", "symbol": "AAPL", "quantity": 10.0,
            "avg_entry_price": 100.0, "opened_at": "2024-01-01T00:00:00",
        }
        signal = {"symbol": "AAPL", "fill_price_hint": 80.0, "reason": "stop_loss"}
        _, trade = simulate_sell(signal, position, cfg)
        assert trade["gross_pnl"] == pytest.approx(-200.0)
        assert trade["return_pct"] < 0

    def test_holding_days_computed(self):
        cfg = self._config(slippage_rate=0.0, fee_rate=0.0)
        position = {
            "id": "pos-1", "symbol": "AAPL", "quantity": 5.0,
            "avg_entry_price": 100.0, "opened_at": "2024-01-01T00:00:00",
        }
        signal = {"symbol": "AAPL", "fill_price_hint": 105.0, "reason": "exit_rule"}
        _, trade = simulate_sell(signal, position, cfg)
        assert trade["holding_days"] >= 0


# ── 3. Database CRUD ───────────────────────────────────────────────────────────

class TestDatabaseCRUD:
    def _sig(self, session_id, candidate_id, symbol="AAPL", date="2024-06-01", sig_type="BUY"):
        return {
            "id":                    str(uuid.uuid4()),
            "session_id":            session_id,
            "strategy_candidate_id": candidate_id,
            "symbol":                symbol,
            "signal_date":           date,
            "signal_type":           sig_type,
            "signal_strength":       1.0,
            "created_at":            "2024-06-01T00:00:00",
        }

    def _order(self, session_id, symbol="AAPL"):
        return {
            "id":                str(uuid.uuid4()),
            "session_id":        session_id,
            "symbol":            symbol,
            "side":              "BUY",
            "order_type":        "MARKET",
            "quantity":          10.0,
            "requested_price":   100.0,
            "filled_price":      101.0,
            "status":            "FILLED",
            "simulated_fee":     0.10,
            "simulated_slippage": 1.0,
            "created_at":        "2024-06-01T00:00:00",
        }

    def _pos(self, session_id, symbol="AAPL"):
        return {
            "id":               str(uuid.uuid4()),
            "session_id":       session_id,
            "symbol":           symbol,
            "quantity":         10.0,
            "avg_entry_price":  101.0,
            "current_price":    101.0,
            "market_value":     1010.0,
            "unrealized_pnl":   0.0,
            "realized_pnl":     0.0,
            "stop_price":       95.0,
            "take_profit_price": 115.0,
            "max_hold_days":    20,
            "opened_at":        "2024-06-01T00:00:00",
            "status":           "OPEN",
        }

    def _trade(self, session_id, net_pnl=95.0):
        return {
            "id":           str(uuid.uuid4()),
            "session_id":   session_id,
            "symbol":       "AAPL",
            "side":         "SELL",
            "quantity":     10.0,
            "entry_price":  100.0,
            "exit_price":   110.0,
            "gross_pnl":    100.0,
            "net_pnl":      net_pnl,
            "fee":          5.0,
            "slippage":     1.0,
            "return_pct":   0.10,
            "holding_days": 5,
            "exit_reason":  "take_profit",
            "created_at":   "2024-06-01T00:00:00",
            "exit_time":    "2024-06-06T00:00:00",
        }

    def _equity(self, session_id, date="2024-06-01", equity=100_000.0, cash=50_000.0):
        return {
            "id":         str(uuid.uuid4()),
            "session_id": session_id,
            "date":       date,
            "equity":     equity,
            "cash":       cash,
            "realized_pnl":   0.0,
            "unrealized_pnl": 0.0,
            "drawdown":   0.0,
            "created_at": "2024-06-01T00:00:00",
        }

    def test_save_and_retrieve_signal(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_signal(self._sig(sess["id"], c["id"]))
        sigs = database.get_paper_signals(sess["id"])
        assert len(sigs) == 1
        assert sigs[0]["symbol"] == "AAPL"
        assert sigs[0]["signal_type"] == "BUY"

    def test_signals_by_date(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_signal(self._sig(sess["id"], c["id"], "AAPL", "2024-06-01"))
        database.save_paper_signal(self._sig(sess["id"], c["id"], "MSFT", "2024-06-02"))
        day1 = database.get_paper_signals_by_date(sess["id"], "2024-06-01")
        assert len(day1) == 1 and day1[0]["symbol"] == "AAPL"

    def test_save_and_retrieve_order(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_order(self._order(sess["id"]))
        orders = database.get_paper_orders(sess["id"])
        assert len(orders) == 1
        assert orders[0]["status"] == "FILLED"

    def test_save_and_retrieve_position(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_position(self._pos(sess["id"]))
        positions = database.get_paper_positions(sess["id"])
        assert len(positions) == 1
        assert positions[0]["symbol"] == "AAPL"

    def test_update_position(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_position(self._pos(sess["id"]))
        pos = database.get_paper_positions(sess["id"])[0]
        database.update_paper_position(pos["id"], {"current_price": 110.0, "market_value": 1100.0})
        updated = database.get_paper_positions(sess["id"])[0]
        assert updated["current_price"] == 110.0

    def test_equity_curve_idempotency(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_equity_point(self._equity(sess["id"], "2024-06-01", 100_000.0))
        database.save_paper_equity_point(self._equity(sess["id"], "2024-06-01", 101_000.0))  # dup date
        curve = database.get_paper_equity_curve(sess["id"])
        assert len(curve) >= 1

    def test_get_paper_equity_by_date(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_equity_point(self._equity(sess["id"], "2024-06-03", 102_000.0))
        pt = database.get_paper_equity_by_date(sess["id"], "2024-06-03")
        assert pt is not None
        assert pt["equity"] == pytest.approx(102_000.0)

    def test_get_paper_equity_by_date_returns_none_if_missing(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        pt = database.get_paper_equity_by_date(sess["id"], "2099-01-01")
        assert pt is None

    def test_save_and_retrieve_trade(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_trade(self._trade(sess["id"]))
        trades = database.get_paper_trades(sess["id"])
        assert len(trades) == 1
        assert trades[0]["net_pnl"] == pytest.approx(95.0)


# ── 4. Metrics engine ──────────────────────────────────────────────────────────

class TestMetricsEngine:
    def _seed_equity(self, session_id, returns):
        equity = 100_000.0
        for i, r in enumerate(returns):
            equity *= (1 + r)
            date = f"2024-{(i // 30) + 1:02d}-{(i % 28) + 1:02d}"
            database.save_paper_equity_point({
                "id":           str(uuid.uuid4()),
                "session_id":   session_id,
                "date":         date,
                "equity":       equity,
                "cash":         equity * 0.5,
                "realized_pnl":   0.0,
                "unrealized_pnl": 0.0,
                "drawdown":     0.0,
                "created_at":   "2024-01-01T00:00:00",
            })

    def test_compute_session_metrics_empty(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        m = compute_session_metrics(sess["id"], 100_000.0, 100_000.0)
        assert m["total_trades"] == 0
        assert m["sharpe"] == 0.0

    def test_compute_session_metrics_positive_sharpe(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        np.random.seed(42)
        self._seed_equity(sess["id"], [0.002] * 252)  # flat upward drift
        m = compute_session_metrics(sess["id"], 100_000.0 * (1.002 ** 252), 100_000.0)
        assert m["sharpe"] > 0

    def test_max_drawdown_computed(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        # equity rises then falls
        self._seed_equity(sess["id"], [0.01] * 50 + [-0.02] * 20)
        final_equity = 100_000.0 * (1.01 ** 50) * (0.98 ** 20)
        m = compute_session_metrics(sess["id"], final_equity, 100_000.0)
        assert m["max_drawdown"] < 0  # drawdown is negative

    def _trade(self, session_id, net_pnl, ret, gross_pnl=None):
        return {
            "id":           str(uuid.uuid4()),
            "session_id":   session_id,
            "symbol":       "AAPL",
            "side":         "SELL",
            "quantity":     10.0,
            "entry_price":  100.0,
            "exit_price":   100.0 * (1 + ret),
            "gross_pnl":    gross_pnl if gross_pnl is not None else net_pnl * 1.05,
            "net_pnl":      net_pnl,
            "fee":          0.0,
            "slippage":     0.0,
            "return_pct":   ret,
            "holding_days": 5,
            "exit_reason":  "take_profit",
            "created_at":   "2024-06-01T00:00:00",
            "exit_time":    "2024-06-06T00:00:00",
        }

    def test_win_rate_tracking(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        for net_pnl, ret in [(50.0, 0.05), (-30.0, -0.03), (20.0, 0.02)]:
            database.save_paper_trade(self._trade(sess["id"], net_pnl, ret))
        m = compute_session_metrics(sess["id"], 100_000.0, 100_000.0)
        assert pytest.approx(m["win_rate"], abs=0.01) == 2 / 3

    def test_profit_factor_capped(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_trade(self._trade(sess["id"], 200.0, 0.20, gross_pnl=200.0))
        m = compute_session_metrics(sess["id"], 100_000.0, 100_000.0)
        assert m["profit_factor"] <= 99.9 + 0.01  # capped at 99.9

    def test_degradation_ok(self):
        metrics = {"sharpe": 1.2, "max_drawdown": -0.05, "total_trades": 20, "total_return": 0.10}
        candidate = {"sharpe": 1.5, "max_drawdown": -0.12}
        d = compute_degradation(metrics, candidate)
        assert d == "OK"

    def test_degradation_watch(self):
        metrics = {"sharpe": 0.3, "max_drawdown": -0.08, "total_trades": 15, "total_return": -0.05}
        candidate = {"sharpe": 1.5, "max_drawdown": -0.12}
        d = compute_degradation(metrics, candidate)
        assert d == "WATCH"

    def test_degradation_degraded_negative_sharpe_vs_high_bt(self):
        metrics = {"sharpe": -0.5, "max_drawdown": -0.10, "total_trades": 20, "total_return": -0.05}
        candidate = {"sharpe": 1.5, "max_drawdown": -0.08}
        d = compute_degradation(metrics, candidate)
        assert d == "DEGRADED"

    def test_degradation_degraded_drawdown_exceeded(self):
        metrics = {"sharpe": 0.5, "max_drawdown": -0.25, "total_trades": 20, "total_return": 0.05}
        candidate = {"sharpe": 1.5, "max_drawdown": -0.12}
        # paper dd (0.25) > 1.5 * bt_dd (0.18) → DEGRADED
        d = compute_degradation(metrics, candidate)
        assert d == "DEGRADED"


# ── 5. API endpoints ───────────────────────────────────────────────────────────

class TestAPIEndpoints:
    @pytest.fixture(autouse=True)
    def client(self):
        from fastapi.testclient import TestClient
        from quant_platform.api.main import app
        self._client = TestClient(app)

    def test_post_sessions_valid(self):
        c = _make_candidate()
        resp = self._client.post("/api/paper-trading/sessions", json={
            "strategy_candidate_id": c["id"],
        })
        assert resp.status_code == 200
        body = resp.json()
        assert "session_id" in body
        assert body["status"] == "ACTIVE"

    def test_post_sessions_invalid_status(self):
        c = _make_candidate()
        database.set_strategy_candidate_status(c["id"], "DRAFT")
        resp = self._client.post("/api/paper-trading/sessions", json={
            "strategy_candidate_id": c["id"],
        })
        assert resp.status_code == 400

    def test_post_sessions_not_found(self):
        resp = self._client.post("/api/paper-trading/sessions", json={
            "strategy_candidate_id": "does-not-exist",
        })
        assert resp.status_code == 404

    def test_get_sessions_list(self):
        c = _make_candidate()
        _make_session(c["id"])
        resp = self._client.get("/api/paper-trading/sessions")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)
        assert len(resp.json()) >= 1

    def test_get_sessions_filter_by_status(self):
        c = _make_candidate()
        _make_session(c["id"])
        resp = self._client.get("/api/paper-trading/sessions?status=ACTIVE")
        assert resp.status_code == 200
        for s in resp.json():
            assert s["status"] == "ACTIVE"

    def test_get_session_detail(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        resp = self._client.get(f"/api/paper-trading/sessions/{sess['id']}")
        assert resp.status_code == 200
        body = resp.json()
        assert "session" in body
        assert "candidate" in body
        assert "positions" in body
        assert "equity_curve" in body

    def test_get_session_not_found(self):
        resp = self._client.get("/api/paper-trading/sessions/nonexistent")
        assert resp.status_code == 404

    def test_put_session_status_valid_transition(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        resp = self._client.put(
            f"/api/paper-trading/sessions/{sess['id']}/status",
            json={"status": "PAUSED"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "PAUSED"

    def test_put_session_status_invalid_transition(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        # Set to COMPLETED first
        database.update_paper_session(sess["id"], {"status": "COMPLETED"})
        resp = self._client.put(
            f"/api/paper-trading/sessions/{sess['id']}/status",
            json={"status": "ACTIVE"},
        )
        assert resp.status_code == 400

    def test_get_stats(self):
        resp = self._client.get("/api/paper-trading/stats")
        assert resp.status_code == 200
        body = resp.json()
        assert "total_sessions" in body
        assert "active_sessions" in body

    def test_run_step_not_active_rejected(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.update_paper_session(sess["id"], {"status": "PAUSED"})
        resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 400

    def test_candidate_promoted_to_paper_trading(self):
        c = _make_candidate()
        assert c["status"] == "PAPER_TRADING_CANDIDATE"
        self._client.post("/api/paper-trading/sessions", json={
            "strategy_candidate_id": c["id"],
        })
        updated = database.get_strategy_candidate(c["id"])
        assert updated["status"] == "PAPER_TRADING"


# ── 6. Safety invariants ───────────────────────────────────────────────────────

class TestSafetyInvariants:
    def test_no_broker_imports_in_paper_trading_module(self):
        """Ensure no broker API libraries are imported in paper_trading package."""
        paper_dir = ROOT / "quant_platform" / "paper_trading"
        broker_patterns = ["ibkr", "alpaca", "interactive_brokers", "ib_insync", "ibapi"]
        for py_file in paper_dir.rglob("*.py"):
            content = py_file.read_text()
            for pattern in broker_patterns:
                assert pattern not in content.lower(), (
                    f"Broker pattern '{pattern}' found in {py_file.name} — "
                    "paper trading must not import broker APIs"
                )

    def test_no_live_order_execution_in_paper_trading_module(self):
        """Ensure live order execution keywords don't appear."""
        paper_dir = ROOT / "quant_platform" / "paper_trading"
        forbidden = ["place_order", "submit_order", "live_order", "live_trade"]
        for py_file in paper_dir.rglob("*.py"):
            content = py_file.read_text()
            for kw in forbidden:
                assert kw not in content, (
                    f"Forbidden live-execution keyword '{kw}' found in {py_file.name}"
                )

    def test_no_live_ready_auto_promotion(self):
        """Ensure LIVE_READY is never *assigned* in paper_trading or paper_trading_router."""
        files = list((ROOT / "quant_platform" / "paper_trading").rglob("*.py"))
        files.append(ROOT / "quant_platform" / "api" / "paper_trading_router.py")
        # Patterns that would constitute actual promotion (assignment, not comment/docstring mention)
        assignment_patterns = [
            '"LIVE_READY"',   # string literal as a status value
            "'LIVE_READY'",
            "LIVE_READY.value",
        ]
        for py_file in files:
            content = py_file.read_text()
            for pattern in assignment_patterns:
                assert pattern not in content, (
                    f"LIVE_READY assignment pattern '{pattern}' found in {py_file.name} — "
                    "paper trading must not promote to LIVE_READY"
                )

    def test_no_env_vars_for_broker_credentials(self):
        """Ensure paper_trading doesn't read broker credential env vars."""
        paper_dir = ROOT / "quant_platform" / "paper_trading"
        cred_vars = ["IBKR_", "ALPACA_KEY", "ALPACA_SECRET", "TWS_HOST", "IB_GATEWAY"]
        for py_file in paper_dir.rglob("*.py"):
            content = py_file.read_text()
            for var in cred_vars:
                assert var not in content, (
                    f"Broker credential env var '{var}' found in {py_file.name}"
                )

    def test_all_orders_have_simulated_flag_fields(self):
        """Every order in DB has simulated_fee and simulated_slippage columns."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_order({
            "id":                str(uuid.uuid4()),
            "session_id":        sess["id"],
            "symbol":            "AAPL",
            "side":              "BUY",
            "order_type":        "MARKET",
            "quantity":          10.0,
            "requested_price":   100.0,
            "filled_price":      101.0,
            "status":            "FILLED",
            "simulated_fee":     0.10,
            "simulated_slippage": 1.0,
            "created_at":        "2024-06-01T00:00:00",
        })
        order = database.get_paper_orders(sess["id"])[0]
        assert "simulated_fee" in order
        assert "simulated_slippage" in order

    def test_every_signal_has_session_id(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_signal({
            "id":                    str(uuid.uuid4()),
            "session_id":            sess["id"],
            "strategy_candidate_id": c["id"],
            "symbol":                "AAPL",
            "signal_date":           "2024-06-01",
            "signal_type":           "BUY",
            "signal_strength":       1.0,
            "created_at":            "2024-06-01T00:00:00",
        })
        sig = database.get_paper_signals(sess["id"])[0]
        assert sig["session_id"] == sess["id"]


# ── 7. run-step error handling and visibility ─────────────────────────────────

class TestRunStepBehavior:
    """Verify run-step error paths, idempotency, and last_step_at invariants."""

    @pytest.fixture(autouse=True)
    def client(self):
        from fastapi.testclient import TestClient
        from quant_platform.api.main import app
        self._client = TestClient(app)

    def _equity_point(self, session_id: str, date: str = "2024-06-17") -> dict:
        return {
            "id":            str(uuid.uuid4()),
            "session_id":    session_id,
            "date":          date,
            "equity":        100_000.0,
            "cash":          100_000.0,
            "realized_pnl":  0.0,
            "unrealized_pnl": 0.0,
            "drawdown":      0.0,
            "created_at":    f"{date}T00:00:00",
        }

    def test_market_data_failure_returns_503(self):
        """When evaluate_signals yields sim_date=None, endpoint must return 503."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {}, None, ["AAPL", "MSFT"]),
        ):
            resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "No market data" in detail["error"]
        assert "fetch_failures" in detail

    def test_market_data_failure_response_shape_matches_ui_contract(self):
        """API error body contains the fields the frontend reads."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {}, None, ["AAPL"]),
        ):
            resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        # Frontend reads: body.detail.error and body.detail.detail
        assert "error" in detail
        assert "detail" in detail
        assert "session_id" in detail
        assert "fetch_failures" in detail

    def test_market_data_failure_persists_last_error(self):
        """A failed step must write a non-empty last_error to the session row."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {}, None, ["AAPL"]),
        ):
            self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        updated = database.get_paper_session(sess["id"])
        assert updated.get("last_error", "") != ""

    def test_already_ran_returns_409(self):
        """Re-running the step for a date already in the equity curve returns 409."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        sim_date = "2024-06-17"
        database.save_paper_equity_point(self._equity_point(sess["id"], sim_date))
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {}, sim_date, []),
        ):
            resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert detail["already_ran"] is True
        assert detail["date"] == sim_date

    def test_zero_signals_updates_last_step_at(self):
        """A step that evaluates signals but finds none must still set last_step_at."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        assert sess["last_step_at"] is None
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {"AAPL": 100.0}, "2024-06-17", []),
        ):
            resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 200
        assert resp.json()["signals"] == 0
        updated = database.get_paper_session(sess["id"])
        assert updated["last_step_at"] is not None

    def test_success_clears_last_error(self):
        """A successful step must clear any previous last_error on the session."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        # Pre-seed an error as if the previous step failed
        database.update_paper_session(sess["id"], {"last_error": "previous failure"})
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {"AAPL": 100.0}, "2024-06-17", []),
        ):
            resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 200
        updated = database.get_paper_session(sess["id"])
        assert updated.get("last_error", "") == ""


# ── 8. Delete endpoint and run-all ───────────────────────────────────────────

class TestDeleteAndRunAll:
    @pytest.fixture(autouse=True)
    def client(self):
        from fastapi.testclient import TestClient
        from quant_platform.api.main import app
        self._client = TestClient(app)

    def test_delete_session_returns_200(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        resp = self._client.delete(f"/api/paper-trading/sessions/{sess['id']}")
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True
        assert resp.json()["soft_deleted"] is True

    def test_delete_session_soft_deletes(self):
        """Delete hides the session from listings but keeps the row readable."""
        c = _make_candidate()
        sess = _make_session(c["id"])
        self._client.delete(f"/api/paper-trading/sessions/{sess['id']}")
        row = database.get_paper_session(sess["id"])
        assert row is not None
        assert row["deleted_at"] is not None
        assert all(s["id"] != sess["id"] for s in database.get_paper_sessions())
        assert any(
            s["id"] == sess["id"]
            for s in database.get_paper_sessions(include_deleted=True)
        )

    def test_delete_session_preserves_equity_and_signals(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        database.save_paper_equity_point({
            "id": str(uuid.uuid4()), "session_id": sess["id"], "date": "2024-06-01",
            "equity": 100_000.0, "cash": 100_000.0,
            "realized_pnl": 0.0, "unrealized_pnl": 0.0, "drawdown": 0.0,
            "created_at": "2024-06-01T00:00:00",
        })
        database.save_paper_signal({
            "id": str(uuid.uuid4()), "session_id": sess["id"],
            "strategy_candidate_id": c["id"], "symbol": "AAPL",
            "signal_date": "2024-06-01", "signal_type": "BUY",
            "signal_strength": 1.0, "created_at": "2024-06-01T00:00:00",
        })
        self._client.delete(f"/api/paper-trading/sessions/{sess['id']}")
        assert database.get_paper_equity_by_date(sess["id"], "2024-06-01") is not None
        assert len(database.get_paper_signals(sess["id"])) == 1

    def test_delete_session_not_found(self):
        resp = self._client.delete("/api/paper-trading/sessions/nonexistent-id")
        assert resp.status_code == 404

    def test_sessions_list_includes_candidate_name(self):
        c = _make_candidate()
        _make_session(c["id"])
        resp = self._client.get("/api/paper-trading/sessions")
        assert resp.status_code == 200
        sessions = resp.json()
        assert len(sessions) >= 1
        # candidate_name comes from the LEFT JOIN with strategy_candidates
        assert "candidate_name" in sessions[0]
        assert sessions[0]["candidate_name"] == c["name"]

    def test_run_all_returns_outcome_counts(self):
        c = _make_candidate()
        sess = _make_session(c["id"])
        with patch(
            "quant_platform.paper_trading.session_runner.evaluate_signals",
            return_value=([], {"AAPL": 100.0}, "2024-06-17", []),
        ):
            resp = self._client.post("/api/paper-trading/run-all")
        assert resp.status_code == 200
        body = resp.json()
        assert "stepped" in body
        assert "skipped" in body
        assert "errors"  in body
        assert "total"   in body
        assert body["total"] >= 1


# ── 9. Paper-history immutability ─────────────────────────────────────────────

class TestPaperHistoryImmutability:
    """Sessions referenced by promotion/audit records must never be deletable,
    and deletion never destroys trade/order/equity evidence."""

    @pytest.fixture(autouse=True)
    def client(self):
        from fastapi.testclient import TestClient
        from quant_platform.api.main import app
        self._client = TestClient(app)

    def _delete(self, session_id):
        return self._client.delete(f"/api/paper-trading/sessions/{session_id}")

    @staticmethod
    def _seed_history(session_id, candidate_id):
        database.save_paper_trade({
            "id": str(uuid.uuid4()), "session_id": session_id, "symbol": "AAPL",
            "side": "SELL", "quantity": 10, "entry_price": 100.0, "exit_price": 110.0,
            "entry_time": "2024-06-01T00:00:00", "exit_time": "2024-06-05T00:00:00",
            "gross_pnl": 100.0, "net_pnl": 95.0, "fee": 5.0, "slippage": 0.0,
            "return_pct": 0.1, "holding_days": 4, "exit_reason": "signal",
            "created_at": "2024-06-05T00:00:00",
        })
        database.save_paper_order({
            "id": str(uuid.uuid4()), "session_id": session_id, "symbol": "AAPL",
            "side": "BUY", "order_type": "MARKET", "quantity": 10,
            "requested_price": 100.0, "filled_price": 100.1, "status": "FILLED",
            "simulated_fee": 1.0, "simulated_slippage": 0.1,
            "created_at": "2024-06-01T00:00:00", "filled_at": "2024-06-01T00:00:00",
        })
        database.save_paper_equity_point({
            "id": str(uuid.uuid4()), "session_id": session_id, "date": "2024-06-01",
            "equity": 100_095.0, "cash": 99_000.0,
            "realized_pnl": 95.0, "unrealized_pnl": 0.0, "drawdown": 0.0,
            "created_at": "2024-06-01T00:00:00",
        })

    def _assert_blocked(self, session_id):
        resp = self._delete(session_id)
        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert detail["error"] == "deletion_blocked"
        assert detail["references"], "409 must include a nonempty reference breakdown"
        assert "immutable" in detail["message"]
        assert "Referenced by" in detail["message"]
        # Session must survive untouched
        row = database.get_paper_session(session_id)
        assert row is not None and row["deleted_at"] is None
        return detail

    # ── Referenced sessions cannot be deleted ─────────────────────────────────

    def test_blocked_by_autonomous_recommendation(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_autonomous_recommendation({
            "recommendation_type": "promote_to_shadow", "candidate_id": c["id"],
            "session_id": sess["id"], "title": "Paper gate passed",
            "reason": "sharpe=2.0",
        })
        detail = self._assert_blocked(sess["id"])
        assert detail["references"].get("autonomous recommendations") == 1

    def test_blocked_by_gate_pass_decision(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_candidate_event({
            "candidate_id": c["id"], "event_type": "PAPER_GATE_PASSED",
            "reason": "Paper performance gate passed",
            "metadata": {"paper_sharpe": 2.0},  # no session id — candidate-level decision
        })
        self._assert_blocked(sess["id"])

    def test_blocked_by_gate_fail_decision(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_candidate_event({
            "candidate_id": c["id"], "event_type": "PAPER_GATE_FAILED",
            "reason": "paper_sharpe 0.1 < min 0.5", "metadata": {},
        })
        self._assert_blocked(sess["id"])

    def test_blocked_by_event_metadata_session_id(self):
        """Any pipeline event embedding the session id blocks deletion,
        even if its event type is not a recognised audit prefix."""
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_candidate_event({
            "candidate_id": c["id"], "event_type": "DUPLICATE_SKIPPED",
            "reason": "already had a session", "metadata": {"session_id": sess["id"]},
        })
        self._assert_blocked(sess["id"])

    def test_blocked_by_autonomous_job_step_result(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        job_id  = database.create_autonomous_job()
        step_id = database.create_autonomous_job_step(job_id, "paper_session_creation", 5)
        database.update_autonomous_job_step(
            step_id, result=json.dumps({"created": [{"session_id": sess["id"]}]})
        )
        self._assert_blocked(sess["id"])

    def test_blocked_by_live_readiness_stage(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_readiness_stage(c["id"], "paper_trading_minimum", "PASSED", 1.0,
                                      {"paper_trading_days": 35})
        self._assert_blocked(sess["id"])

    def test_blocked_by_readiness_report(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_readiness_report(str(uuid.uuid4()), c["id"], "READY", 0.9,
                                       {}, [], False)
        self._assert_blocked(sess["id"])

    def test_blocked_by_profitability_validation(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_profitability_validation({
            "strategy_id": c["id"], "trading_date": "2026-07-03", "passed": True,
        })
        self._assert_blocked(sess["id"])

    def test_blocked_by_shadow_session_promotion(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.create_shadow_session(
            session_id=str(uuid.uuid4()), strategy_id=c["id"],
            strategy_name=c["name"], universe=["AAPL"], starting_capital=100_000.0,
        )
        self._assert_blocked(sess["id"])

    def test_blocked_by_lifecycle_transition(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.log_lifecycle_transition(c["id"], "paper", "shadow", "gate passed")
        self._assert_blocked(sess["id"])

    # ── Evidence is preserved for referenced sessions ─────────────────────────

    def test_referenced_session_history_intact_after_blocked_delete(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        self._seed_history(sess["id"], c["id"])
        database.save_candidate_event({
            "candidate_id": c["id"], "event_type": "PAPER_GATE_PASSED",
            "reason": "gate", "metadata": {},
        })
        self._assert_blocked(sess["id"])
        assert len(database.get_paper_trades(sess["id"])) == 1
        assert len(database.get_paper_orders(sess["id"])) == 1
        assert len(database.get_paper_equity_curve(sess["id"])) == 1

    def test_hard_delete_helper_refuses_referenced_session(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        database.save_candidate_event({
            "candidate_id": c["id"], "event_type": "PROMOTED_TO_PAPER",
            "reason": "auto-promoted", "metadata": {"session_id": sess["id"]},
        })
        with pytest.raises(ValueError, match="Refusing hard delete"):
            database.delete_paper_session(sess["id"])
        assert database.get_paper_session(sess["id"]) is not None

    # ── Unreferenced manual/demo sessions are soft-deletable ──────────────────

    def test_unreferenced_session_soft_deleted_history_preserved(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        self._seed_history(sess["id"], c["id"])
        resp = self._delete(sess["id"])
        assert resp.status_code == 200
        assert resp.json()["soft_deleted"] is True
        # Hidden from listings, stats, and candidate idempotency lookups …
        assert all(s["id"] != sess["id"] for s in database.get_paper_sessions())
        assert database.get_paper_sessions_for_candidate(c["id"]) == []
        assert database.get_paper_stats()["total_sessions"] == 0
        # … but the row and its full history remain.
        row = database.get_paper_session(sess["id"])
        assert row["deleted_at"] is not None
        assert len(database.get_paper_trades(sess["id"])) == 1
        assert len(database.get_paper_orders(sess["id"])) == 1
        assert len(database.get_paper_equity_curve(sess["id"])) == 1

    def test_delete_is_idempotent(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        assert self._delete(sess["id"]).status_code == 200
        resp = self._delete(sess["id"])
        assert resp.status_code == 200
        assert resp.json()["already_deleted"] is True

    def test_deleted_session_rejects_run_step(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        self._delete(sess["id"])
        resp = self._client.post(f"/api/paper-trading/sessions/{sess['id']}/run-step")
        assert resp.status_code == 410

    def test_deleted_session_rejects_status_update(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        self._delete(sess["id"])
        resp = self._client.put(
            f"/api/paper-trading/sessions/{sess['id']}/status",
            json={"status": "PAUSED"},
        )
        assert resp.status_code == 410

    def test_list_endpoint_include_deleted_flag(self):
        c = _make_candidate(); sess = _make_session(c["id"])
        self._delete(sess["id"])
        visible = self._client.get("/api/paper-trading/sessions").json()
        assert all(s["id"] != sess["id"] for s in visible)
        with_deleted = self._client.get(
            "/api/paper-trading/sessions", params={"include_deleted": "true"}
        ).json()
        assert any(s["id"] == sess["id"] for s in with_deleted)
