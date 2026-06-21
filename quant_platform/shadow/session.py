"""
Shadow Session Manager.

A shadow session runs a strategy on live market data, generating real
signals and hypothetical fills, without sending any broker orders.

Lifecycle
─────────
  create_session()  → session_id
  attach_broker()   → ShadowBroker bound to that session
  run_tick()        → feed prices, execute signals, persist events
  record_snapshot() → daily PnL snapshot
  close_session()   → compute final metrics, promote if eligible
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ..core import database
from ..execution.brokers.shadow import ShadowBroker
from ..execution.brokers.base import OrderSide, OrderType

logger = logging.getLogger(__name__)


@dataclass
class ShadowSession:
    session_id: str
    strategy_id: str
    strategy_name: str
    universe: list[str]
    starting_capital: float
    created_at: str
    status: str = "active"          # active | closed | promoted | failed
    broker: ShadowBroker | None = None


@dataclass
class ShadowMetrics:
    n_days: int
    total_return_pct: float
    sharpe: float
    sortino: float
    max_drawdown_pct: float
    win_rate: float
    total_trades: int
    gross_pnl: float
    total_cost: float
    net_pnl: float
    equity_curve: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_days": self.n_days,
            "total_return_pct": round(self.total_return_pct, 4),
            "sharpe": round(self.sharpe, 3),
            "sortino": round(self.sortino, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "win_rate": round(self.win_rate, 4),
            "total_trades": self.total_trades,
            "gross_pnl": round(self.gross_pnl, 2),
            "total_cost": round(self.total_cost, 2),
            "net_pnl": round(self.net_pnl, 2),
        }


class ShadowSessionManager:
    """Creates and manages shadow trading sessions."""

    def create_session(
        self,
        strategy_id: str,
        strategy_name: str,
        universe: list[str],
        starting_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_pct: float = 0.001,
    ) -> ShadowSession:
        session_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()

        database.create_shadow_session(
            session_id=session_id,
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            universe=universe,
            starting_capital=starting_capital,
            commission_rate=commission_rate,
            slippage_pct=slippage_pct,
        )

        broker = ShadowBroker(
            session_id=session_id,
            starting_capital=starting_capital,
            commission_rate=commission_rate,
            slippage_pct=slippage_pct,
        )

        session = ShadowSession(
            session_id=session_id,
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            universe=universe,
            starting_capital=starting_capital,
            created_at=now,
            broker=broker,
        )
        logger.info("Shadow session created: %s (strategy=%s)", session_id, strategy_name)
        return session

    def get_session(self, session_id: str) -> dict | None:
        return database.get_shadow_session(session_id)

    def list_sessions(self, status: str | None = None) -> list[dict]:
        return database.list_shadow_sessions(status=status)

    def record_daily_snapshot(self, session: ShadowSession, date: str) -> None:
        if session.broker:
            session.broker.record_pnl_snapshot(date)

    def compute_metrics(self, session_id: str) -> ShadowMetrics | None:
        snapshots = database.get_shadow_pnl_snapshots(session_id)
        if len(snapshots) < 2:
            return None

        equity = pd.Series([s["equity"] for s in snapshots])
        returns = equity.pct_change().dropna()

        if len(returns) < 2:
            return None

        import numpy as np
        _rf = 0.05
        _td = 252
        ann_factor = _td / max(1, len(returns))
        total_ret = float(equity.iloc[-1] / equity.iloc[0] - 1)
        ann_vol = float(returns.std()) * (252 ** 0.5) + 1e-9
        ann_ret = float((1 + total_ret) ** ann_factor - 1)
        sharpe = (ann_ret - _rf) / ann_vol

        downside = returns[returns < 0]
        sortino_vol = float(downside.std()) * (252 ** 0.5) + 1e-9 if len(downside) > 2 else ann_vol
        sortino = (ann_ret - _rf) / sortino_vol

        peak = equity.cummax()
        max_dd = float(((equity - peak) / peak).min()) * 100

        fills = database.get_shadow_fills(session_id)
        total_trades = len(fills)
        gross_pnl = sum(f.get("realised_pnl", 0) or 0 for f in fills)
        total_cost = sum(f.get("commission", 0) or 0 for f in fills)
        net_pnl = gross_pnl - total_cost

        sell_fills = [f for f in fills if f.get("side") == "sell"]
        win_rate = (
            sum(1 for f in sell_fills if (f.get("realised_pnl") or 0) > 0) / max(1, len(sell_fills))
        )

        return ShadowMetrics(
            n_days=len(snapshots),
            total_return_pct=total_ret * 100,
            sharpe=sharpe,
            sortino=sortino,
            max_drawdown_pct=max_dd,
            win_rate=win_rate,
            total_trades=total_trades,
            gross_pnl=gross_pnl,
            total_cost=total_cost,
            net_pnl=net_pnl,
            equity_curve=[s["equity"] for s in snapshots],
        )

    def close_session(
        self, session_id: str, reason: str = "manual"
    ) -> ShadowMetrics | None:
        metrics = self.compute_metrics(session_id)
        metrics_dict = metrics.to_dict() if metrics else {}
        database.close_shadow_session(session_id, metrics_dict, reason)
        logger.info("Shadow session %s closed (%s)", session_id, reason)
        return metrics
