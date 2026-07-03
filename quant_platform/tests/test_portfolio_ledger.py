"""Tests for the Phase 5.0 append-only portfolio ledger."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.core import database
from quant_platform.portfolio_risk import ledger


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "test_portfolio_ledger.db"
    database.init(str(db_path))
    yield database


def _save_filled_order(strategy_id: str, symbol: str, side: str, quantity: float, price: float,
                        trading_date: str = "2026-07-02") -> tuple[str, str]:
    """Insert a decision + a matching *filled* order, return (decision_id, order_id)."""
    idem_key = str(uuid.uuid4())
    decision = {
        "strategy_id": strategy_id, "trading_date": trading_date, "symbol": symbol,
        "signal": "BUY" if side == "buy" else "SELL", "signal_version": "1",
        "target_position": quantity if side == "buy" else 0, "current_position": 0,
        "order_side": side, "quantity": quantity, "estimated_price": price,
        "risk_result": {}, "status": "submitted", "reason": "", "idempotency_key": idem_key,
    }
    decision_id = database.save_ibkr_paper_decision(decision)
    order_id = database.save_ibkr_paper_order({
        "decision_id": decision_id, "strategy_id": strategy_id, "trading_date": trading_date,
        "symbol": symbol, "signal_version": "1", "broker_order_id": f"b-{uuid.uuid4()}",
        "local_order_id": str(uuid.uuid4()), "status": "filled", "raw_response": {},
    })
    return decision_id, order_id


class TestMaterializeNewFills:
    def test_records_fill_and_commission(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 150.0)
        result = ledger.materialize_new_fills("job-1", "2026-07-02")

        assert result["fills_processed"] == 1
        assert result["commissions_recorded"] == 1

        fills = database.get_portfolio_ledger_entries(entry_type="FILL")
        commissions = database.get_portfolio_ledger_entries(entry_type="COMMISSION")
        assert len(fills) == 1
        assert fills[0]["symbol"] == "AAPL"
        assert fills[0]["quantity"] == 10.0
        assert fills[0]["amount"] == -1500.0  # buy = cash outflow
        assert len(commissions) == 1
        assert commissions[0]["amount"] < 0  # commission is a cost

    def test_idempotent_on_rerun(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 150.0)
        ledger.materialize_new_fills("job-1", "2026-07-02")
        result2 = ledger.materialize_new_fills("job-2", "2026-07-02")

        assert result2["fills_processed"] == 0
        assert result2["commissions_recorded"] == 0
        assert len(database.get_portfolio_ledger_entries(entry_type="FILL")) == 1

    def test_skips_orders_already_ledgered(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 150.0)
        ledger.materialize_new_fills("job-1", "2026-07-02")
        processed = database.get_ledger_processed_order_ids()
        assert len(processed) == 1

        # A second, genuinely new order should still be picked up.
        _save_filled_order("s1", "MSFT", "buy", 5, 300.0)
        result = ledger.materialize_new_fills("job-2", "2026-07-02")
        assert result["fills_processed"] == 1

    def test_fifo_realized_pnl_matches_buy_then_sell(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0, trading_date="2026-07-01")
        _save_filled_order("s1", "AAPL", "sell", 10, 110.0, trading_date="2026-07-02")

        result = ledger.materialize_new_fills("job-1", "2026-07-02")
        assert result["realized_pnl_entries"] == 1

        realized = database.get_portfolio_ledger_entries(entry_type="REALIZED_PNL")
        assert len(realized) == 1
        assert realized[0]["amount"] == pytest.approx((110.0 - 100.0) * 10)

    def test_fifo_reuses_after_cost_performance_function(self, db, monkeypatch):
        """Ledger must call the shared FIFO matcher, not reimplement it."""
        calls = []
        original = ledger._fifo_round_trips

        def _spy(fills):
            calls.append(fills)
            return original(fills)

        monkeypatch.setattr(ledger, "_fifo_round_trips", _spy)
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0, trading_date="2026-07-01")
        _save_filled_order("s1", "AAPL", "sell", 10, 110.0, trading_date="2026-07-02")
        ledger.materialize_new_fills("job-1", "2026-07-02")
        assert len(calls) >= 1

    def test_unrealized_pnl_for_open_position(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0, trading_date="2026-07-02")
        database.save_ibkr_account_snapshot({
            "account_id": "DU123", "equity": 100_000, "cash": 99_000,
            "positions": [{"symbol": "AAPL", "quantity": 10, "market_value": 1200.0}],
            "open_orders_count": 0,
        })

        result = ledger.materialize_new_fills("job-1", "2026-07-02")
        assert result["unrealized_pnl_entries"] == 1

        unrealized = database.get_portfolio_ledger_entries(entry_type="UNREALIZED_PNL")
        assert len(unrealized) == 1
        assert unrealized[0]["amount"] == pytest.approx(1200.0 - 1000.0)  # market value - cost basis

    def test_unrealized_pnl_upserted_not_duplicated_across_runs(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0, trading_date="2026-07-02")
        database.save_ibkr_account_snapshot({
            "account_id": "DU123", "equity": 100_000, "cash": 99_000,
            "positions": [{"symbol": "AAPL", "quantity": 10, "market_value": 1200.0}],
            "open_orders_count": 0,
        })
        ledger.materialize_new_fills("job-1", "2026-07-02")
        ledger.materialize_new_fills("job-2", "2026-07-02")

        unrealized = database.get_portfolio_ledger_entries(entry_type="UNREALIZED_PNL")
        assert len(unrealized) == 1  # upserted in place, not appended

    def test_equity_snapshot_upserted_by_trading_date(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0, trading_date="2026-07-02")
        database.save_ibkr_account_snapshot({"account_id": "DU123", "equity": 100_000, "cash": 90_000, "positions": []})

        ledger.materialize_new_fills("job-1", "2026-07-02")
        ledger.materialize_new_fills("job-2", "2026-07-02")  # same day rerun

        snapshots = database.get_portfolio_equity_snapshots()
        assert len(snapshots) == 1
        assert snapshots[0]["trading_date"] == "2026-07-02"

    def test_day_one_no_prior_snapshot_falls_back_to_config_default(self, db):
        equity, source = ledger.resolve_current_equity()
        assert source == "config_fallback"
        assert equity == 100_000.0

        result = ledger.materialize_new_fills("job-1", "2026-07-02")
        assert result["equity_source"] == "config_fallback"
        snapshot = database.get_latest_portfolio_equity_snapshot()
        assert snapshot["equity"] == 100_000.0

    def test_equity_source_prefers_ibkr_snapshot_when_present(self, db):
        database.save_ibkr_account_snapshot({"account_id": "DU123", "equity": 55_000, "cash": 55_000, "positions": []})
        equity, source = ledger.resolve_current_equity()
        assert source == "ibkr_snapshot"
        assert equity == 55_000.0


class TestLedgerQueries:
    def test_get_ledger_entries_filters_by_strategy_and_symbol(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0)
        _save_filled_order("s2", "MSFT", "buy", 5, 300.0)
        ledger.materialize_new_fills("job-1", "2026-07-02")

        s1_entries = ledger.get_ledger_entries(strategy_id="s1")
        assert all(e["strategy_id"] == "s1" for e in s1_entries)
        assert any(e["symbol"] == "AAPL" for e in s1_entries)

        msft_entries = ledger.get_ledger_entries(symbol="MSFT")
        assert all(e["symbol"] == "MSFT" for e in msft_entries)

    def test_compute_realized_pnl_since(self, db):
        _save_filled_order("s1", "AAPL", "buy", 10, 100.0, trading_date="2026-07-01")
        _save_filled_order("s1", "AAPL", "sell", 10, 110.0, trading_date="2026-07-02")
        ledger.materialize_new_fills("job-1", "2026-07-02")

        pnl = ledger.compute_realized_pnl_since("s1", "2026-06-01")
        assert pnl == pytest.approx(100.0)
