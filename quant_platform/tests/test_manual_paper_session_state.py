"""Regression tests for the manual (live_trader) paper-trading state readers.

Two independent paper-trading implementations coexist:

  * the manual live_trader sessions  -> paper_sessions / paper_positions / paper_trades_log
  * the quant_platform sessions      -> paper_trading_* tables

Both used to expose readers named get_paper_positions()/get_paper_trades() at
module level in quant_platform.core.database. The paper_trading_* definitions
appear later in the file, so they silently shadowed the manual ones and every
live_trader read hit the wrong table family: positions written by
upsert_paper_position() were invisible, which dead-ended the "add to existing
position" branch of buy() and made sell() always fail on an insufficient-shares
check.

These tests pin the observable behaviour that regression broke.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trader.paper_trading import session as session_mod
from live_trader.paper_trading.session import PaperTradingSession
from quant_platform.core import database


@pytest.fixture()
def manual_db(tmp_path, monkeypatch):
    """Initialise a throwaway DB and point the live_trader session module at it."""
    db_path = tmp_path / "manual_paper.db"
    database.init(str(db_path))
    # _db() only re-inits when the path is missing; pin it at the tmp file so the
    # session module can never fall back to the repo-local platform.db.
    monkeypatch.setattr(session_mod, "_DB_PATH", db_path)
    yield database


def _new_session(**overrides) -> PaperTradingSession:
    params = {
        "name": "regression-session",
        "strategy_name": "dual_momentum",
        "universe": ["AAA", "BBB"],
        "starting_capital": 10_000.0,
        "commission_rate": 0.0,
    }
    params.update(overrides)
    return PaperTradingSession.create(**params)


class TestManualPaperReadersAreDistinct:
    def test_manual_and_platform_position_readers_are_separate_callables(self, manual_db):
        assert database.get_manual_paper_positions is not database.get_paper_positions

    def test_manual_and_platform_trade_readers_are_separate_callables(self, manual_db):
        assert database.get_manual_paper_trades is not database.get_paper_trades

    def test_manual_position_reader_returns_rows_written_by_manual_writer(self, manual_db):
        sid = database.create_manual_paper_session(
            name="s", strategy_name="dual_momentum", universe=["AAA"],
            starting_capital=1_000.0,
        )
        database.upsert_paper_position(sid, "AAA", 5.0, 20.0, "2026-07-01")

        rows = database.get_manual_paper_positions(sid)

        assert [(r["symbol"], r["shares"], r["avg_cost"]) for r in rows] == [("AAA", 5.0, 20.0)]
        # The paper_trading_* reader must not see manual-session state at all.
        assert database.get_paper_positions(sid) == []

    def test_manual_trade_reader_returns_rows_written_by_manual_writer(self, manual_db):
        sid = database.create_manual_paper_session(
            name="s", strategy_name="dual_momentum", universe=["AAA"],
            starting_capital=1_000.0,
        )
        database.log_paper_trade(sid, "AAA", "buy", 5.0, 20.0, 0.5, pnl=None, reason="entry")

        rows = database.get_manual_paper_trades(sid)

        assert len(rows) == 1
        assert rows[0]["action"] == "buy"
        assert rows[0]["shares"] == 5.0
        assert database.get_paper_trades(sid) == []


class TestManualSessionReadsBackItsOwnState:
    def test_position_is_visible_after_buy(self, manual_db):
        sess = _new_session()

        assert sess.buy("AAA", 10.0, 50.0) is True

        rows = database.get_manual_paper_positions(sess.session_id)
        assert len(rows) == 1
        assert rows[0]["symbol"] == "AAA"
        assert rows[0]["shares"] == pytest.approx(10.0)
        assert rows[0]["avg_cost"] == pytest.approx(50.0)

    def test_second_buy_accumulates_into_the_existing_position(self, manual_db):
        """The shadowed reader returned nothing, so the accumulate branch was dead
        and each buy overwrote the position, discarding shares and cost basis."""
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)

        sess.buy("AAA", 10.0, 70.0)

        rows = database.get_manual_paper_positions(sess.session_id)
        assert len(rows) == 1, "second buy must not create a competing row"
        assert rows[0]["shares"] == pytest.approx(20.0)
        assert rows[0]["avg_cost"] == pytest.approx(60.0)

    def test_sell_succeeds_against_a_previously_bought_position(self, manual_db):
        """sell() read positions through the shadowed reader, so the
        insufficient-shares guard rejected every sell."""
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)

        assert sess.sell("AAA", 4.0, 60.0) is True

        rows = database.get_manual_paper_positions(sess.session_id)
        assert rows[0]["shares"] == pytest.approx(6.0)
        assert rows[0]["avg_cost"] == pytest.approx(50.0)

    def test_full_close_removes_the_position(self, manual_db):
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)

        assert sess.sell("AAA", 10.0, 60.0) is True

        assert database.get_manual_paper_positions(sess.session_id) == []

    def test_sell_without_a_position_is_still_rejected(self, manual_db):
        sess = _new_session()

        assert sess.sell("AAA", 1.0, 60.0) is False

    def test_trade_log_is_visible_after_buy_and_sell(self, manual_db):
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)
        sess.sell("AAA", 4.0, 60.0)

        trades = database.get_manual_paper_trades(sess.session_id)

        assert [t["action"] for t in trades] == ["sell", "buy"]  # newest first
        assert trades[0]["pnl"] == pytest.approx(40.0)

    def test_reloaded_session_reconstructs_cash_from_its_trade_log(self, manual_db):
        """Cash is recomputed from the manual trade log on load; the shadowed
        reader returned no trades, so cash always came back as starting capital."""
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)

        reloaded = PaperTradingSession.load(sess.session_id)

        assert reloaded.cash == pytest.approx(10_000.0 - 500.0)

    def test_reloaded_session_reconstructs_realized_pnl(self, manual_db):
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)
        sess.sell("AAA", 10.0, 60.0)

        reloaded = PaperTradingSession.load(sess.session_id)

        assert reloaded.cash == pytest.approx(10_000.0 + 100.0)

    def test_summary_reports_the_held_position(self, manual_db):
        sess = _new_session()
        sess.buy("AAA", 10.0, 50.0)

        summary = sess.get_summary({"AAA": 55.0})

        assert summary.num_positions == 1
        assert summary.positions[0].symbol == "AAA"
        assert summary.positions[0].shares == pytest.approx(10.0)
        assert summary.market_value == pytest.approx(550.0)
        assert summary.unrealized_pnl == pytest.approx(50.0)

    def test_sessions_do_not_see_each_other_positions(self, manual_db):
        first = _new_session(name="first")
        second = _new_session(name="second")
        first.buy("AAA", 10.0, 50.0)

        assert database.get_manual_paper_positions(second.session_id) == []
        assert len(database.get_manual_paper_positions(first.session_id)) == 1
