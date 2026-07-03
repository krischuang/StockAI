"""Tests for Phase 5.0 portfolio-level risk limits and exposure tracking."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_platform.core import database
from quant_platform.execution import ibkr_paper_pipeline
from quant_platform.execution.brokers.base import OrderSide, OrderStatus
from quant_platform.portfolio_risk.risk_limits import (
    ExposureTracker,
    PortfolioRiskLimits,
    check_portfolio_circuit_breaker,
)


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "test_portfolio_risk.db"
    database.init(str(db_path))
    yield database


def _tracker(**limit_overrides) -> ExposureTracker:
    limits = PortfolioRiskLimits(**limit_overrides)
    return ExposureTracker(limits, starting_equity=100_000)


class TestExposureCaps:
    def test_symbol_exposure_cap_blocks_order(self):
        tracker = _tracker(max_exposure_per_symbol_pct=0.10)
        ok1, *_ = tracker.check_and_reserve("s1", "AAPL", "buy", 50, 150)  # $7,500
        assert ok1 is True
        ok2, limit_type, reason = tracker.check_and_reserve("s2", "AAPL", "buy", 50, 150)  # +$7,500 = $15,000 > 10%
        assert ok2 is False
        assert limit_type == "symbol_cap"

    def test_strategy_exposure_cap_blocks_order(self):
        tracker = _tracker(max_exposure_per_strategy_pct=0.10)
        ok1, *_ = tracker.check_and_reserve("s1", "AAPL", "buy", 30, 150)  # $4,500
        assert ok1 is True
        ok2, limit_type, _ = tracker.check_and_reserve("s1", "MSFT", "buy", 40, 150)  # +$6,000 = $10,500 > 10%
        assert ok2 is False
        assert limit_type == "strategy_cap"

    def test_gross_exposure_cap_blocks_order(self):
        tracker = _tracker(max_total_gross_exposure_pct=0.20, max_exposure_per_symbol_pct=1.0,
                            max_exposure_per_strategy_pct=1.0)
        ok1, *_ = tracker.check_and_reserve("s1", "AAPL", "buy", 100, 150)  # $15,000
        assert ok1 is True
        ok2, limit_type, _ = tracker.check_and_reserve("s2", "MSFT", "buy", 40, 150)  # +$6,000 = $21,000 > 20%
        assert ok2 is False
        assert limit_type == "gross_exposure_cap"

    def test_net_exposure_cap_blocks_order(self):
        tracker = _tracker(max_total_net_exposure_pct=0.10, max_exposure_per_symbol_pct=1.0,
                            max_exposure_per_strategy_pct=1.0, max_total_gross_exposure_pct=1.0)
        ok1, *_ = tracker.check_and_reserve("s1", "AAPL", "buy", 60, 150)  # $9,000 net long
        assert ok1 is True
        ok2, limit_type, _ = tracker.check_and_reserve("s2", "MSFT", "buy", 10, 150)  # +$1,500 = $10,500 net > 10%
        assert ok2 is False
        assert limit_type == "net_exposure_cap"

    def test_concurrent_positions_cap_blocks_new_symbol(self):
        tracker = _tracker(max_concurrent_positions=1, max_exposure_per_symbol_pct=1.0,
                            max_exposure_per_strategy_pct=1.0)
        ok1, *_ = tracker.check_and_reserve("s1", "AAPL", "buy", 10, 100)
        assert ok1 is True
        ok2, limit_type, _ = tracker.check_and_reserve("s1", "MSFT", "buy", 10, 100)
        assert ok2 is False
        assert limit_type == "concurrent_positions_cap"

    def test_min_notional_rejects_dust_orders(self):
        tracker = _tracker(min_order_notional=500.0)
        ok, limit_type, _ = tracker.check_and_reserve("s1", "AAPL", "buy", 1, 10)  # $10 notional
        assert ok is False
        assert limit_type == "min_notional"

    def test_two_strategies_same_symbol_hit_symbol_cap_collectively(self):
        """Defense-in-depth: even if two strategies somehow both trade the same
        symbol (normally blocked upstream by check_eligibility), the tracker's
        per-symbol cap still catches the combined exposure."""
        tracker = _tracker(max_exposure_per_symbol_pct=0.10, max_exposure_per_strategy_pct=1.0)
        ok1, *_ = tracker.check_and_reserve("strategy_a", "AAPL", "buy", 40, 150)  # $6,000
        assert ok1 is True
        ok2, limit_type, _ = tracker.check_and_reserve("strategy_b", "AAPL", "buy", 40, 150)  # +$6,000 = $12,000 > 10%
        assert ok2 is False
        assert limit_type == "symbol_cap"

    def test_sector_and_correlation_caps_are_none_by_default(self):
        limits = PortfolioRiskLimits()
        assert limits.max_exposure_per_sector_pct is None
        assert limits.max_correlated_strategy_exposure_pct is None

    def test_release_restores_headroom(self):
        tracker = _tracker(max_exposure_per_strategy_pct=0.10)
        ok1, *_ = tracker.check_and_reserve("s1", "AAPL", "buy", 30, 150)  # $4,500
        assert ok1 is True
        ok2, *_ = tracker.check_and_reserve("s1", "MSFT", "buy", 40, 150)  # would exceed cap
        assert ok2 is False
        tracker.release("s1", "AAPL", "buy", 30, 150)
        ok3, *_ = tracker.check_and_reserve("s1", "MSFT", "buy", 40, 150)  # headroom restored
        assert ok3 is True

    def test_snapshot_reports_current_exposure(self):
        tracker = _tracker()
        tracker.check_and_reserve("s1", "AAPL", "buy", 10, 100)
        snap = tracker.snapshot()
        assert snap["gross_exposure"] == 1000.0
        assert snap["positions_count"] == 1


class TestPortfolioCircuitBreaker:
    def test_no_history_does_not_halt(self, db):
        halted, reason = check_portfolio_circuit_breaker(PortfolioRiskLimits())
        assert halted is False

    def test_daily_loss_cap_halts_allocation(self, db):
        db.save_portfolio_equity_snapshot({"trading_date": "2026-06-30", "equity": 100_000})
        db.save_portfolio_equity_snapshot({"trading_date": "2026-07-01", "equity": 90_000})  # -10% in a day
        halted, reason = check_portfolio_circuit_breaker(PortfolioRiskLimits(max_daily_portfolio_loss_pct=0.03))
        assert halted is True
        assert reason == "daily_loss_cap"

    def test_weekly_loss_cap_halts_allocation(self, db):
        db.save_portfolio_equity_snapshot({"trading_date": "2026-06-24", "equity": 100_000})
        for i, day in enumerate(["2026-06-25", "2026-06-26", "2026-06-27", "2026-06-28", "2026-06-29", "2026-06-30"]):
            db.save_portfolio_equity_snapshot({"trading_date": day, "equity": 100_000 - (i + 1) * 500})
        db.save_portfolio_equity_snapshot({"trading_date": "2026-07-01", "equity": 92_000})  # -8% over the week
        halted, reason = check_portfolio_circuit_breaker(
            PortfolioRiskLimits(max_daily_portfolio_loss_pct=0.90, max_weekly_portfolio_loss_pct=0.06)
        )
        assert halted is True
        assert reason == "weekly_loss_cap"

    def test_monthly_drawdown_cap_halts_allocation(self, db):
        db.save_portfolio_equity_snapshot({"trading_date": "2026-06-01", "equity": 120_000})  # peak
        db.save_portfolio_equity_snapshot({"trading_date": "2026-07-01", "equity": 95_000})  # ~21% drawdown
        halted, reason = check_portfolio_circuit_breaker(
            PortfolioRiskLimits(
                max_daily_portfolio_loss_pct=0.90, max_weekly_portfolio_loss_pct=0.90,
                max_monthly_drawdown_pct=0.15,
            )
        )
        assert halted is True
        assert reason == "monthly_drawdown_cap"

    def test_healthy_equity_curve_does_not_halt(self, db):
        db.save_portfolio_equity_snapshot({"trading_date": "2026-06-30", "equity": 100_000})
        db.save_portfolio_equity_snapshot({"trading_date": "2026-07-01", "equity": 100_500})
        halted, reason = check_portfolio_circuit_breaker(PortfolioRiskLimits())
        assert halted is False


class TestSubmitDecisionPortfolioRiskGate:
    """submit_decision() with an ExposureTracker rejects before ever reaching
    ExecutionService/SafetyGuardrails, and persists the rejection reason."""

    def _decision(self, **overrides) -> dict:
        base = {
            "id": str(uuid.uuid4()), "strategy_id": "s1", "trading_date": "2026-07-02",
            "symbol": "AAPL", "signal_version": "1", "status": "generated",
            "order_side": "buy", "quantity": 1000, "estimated_price": 150.0,
        }
        base.update(overrides)
        return base

    def test_portfolio_risk_rejection_blocks_before_broker_submit(self, db):
        decision = self._decision()
        database.save_ibkr_paper_decision({**decision, "signal": "BUY", "idempotency_key": str(uuid.uuid4())})

        adapter = MagicMock()
        adapter.account_id = "DU12345"
        svc = MagicMock()

        tracker = _tracker(max_exposure_per_strategy_pct=0.01)  # tiny cap, guaranteed to reject $150,000 order
        result = ibkr_paper_pipeline.submit_decision(decision, adapter, svc, exposure_tracker=tracker)

        assert result["submitted"] is False
        assert result["reason"] == "portfolio_risk_rejected"
        svc.submit.assert_not_called()

        stored = database.get_ibkr_paper_decision_by_key(decision.get("idempotency_key", ""))

    def test_rejection_is_never_silently_dropped(self, db):
        decision = self._decision()
        idem_key = str(uuid.uuid4())
        did = database.save_ibkr_paper_decision({**decision, "signal": "BUY", "idempotency_key": idem_key})
        decision["id"] = did

        adapter = MagicMock()
        adapter.account_id = "DU12345"
        svc = MagicMock()
        tracker = _tracker(max_exposure_per_strategy_pct=0.001)

        ibkr_paper_pipeline.submit_decision(decision, adapter, svc, exposure_tracker=tracker)

        stored = database.get_ibkr_paper_decision_by_key(idem_key)
        assert stored["status"] == "rejected_portfolio_risk"
        assert stored["reason"]

    def test_no_exposure_tracker_preserves_legacy_behavior(self, db):
        """exposure_tracker=None (legacy callers) must not change existing behavior."""
        decision = self._decision(quantity=1)
        idem_key = str(uuid.uuid4())
        did = database.save_ibkr_paper_decision({**decision, "signal": "BUY", "idempotency_key": idem_key})
        decision["id"] = did

        adapter = MagicMock()
        adapter.account_id = "DU12345"
        adapter.health.return_value = {"authenticated": True}
        svc = MagicMock()
        fake_result = MagicMock()
        fake_result.safety.approved = True
        fake_result.order.status = OrderStatus.FILLED
        fake_result.order.order_id = "broker-1"
        fake_result.order.notes = ""
        svc.submit.return_value = fake_result

        result = ibkr_paper_pipeline.submit_decision(decision, adapter, svc)
        assert result["submitted"] is True
        svc.submit.assert_called_once()


class TestIBKRLiveBrokerAdapterStillBlocked:
    def test_place_order_raises_not_implemented(self):
        from quant_platform.execution.adapters import IBKRLiveBrokerAdapter

        adapter = IBKRLiveBrokerAdapter.__new__(IBKRLiveBrokerAdapter)
        with pytest.raises(NotImplementedError):
            adapter.place_order(symbol="AAPL", side=OrderSide.BUY, quantity=1)
