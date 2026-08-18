"""
PaperTradingRunner: executes one full daily paper trading cycle for a session.

Cycle:
  1. Load session from DB
  2. Fetch market data for universe
  3. Check stop-loss / take-profit exits
  4. Run strategy → signals
  5. Risk-size entries via RiskManager
  6. Execute via session (buys/sells)
  7. Snapshot equity to DB
  8. Return summary dict
"""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

import yaml

from quant_platform.core.timeutils import now_syd_iso

from ..data.fetcher import fetch_universe
from ..risk.manager import RiskManager
from ..strategies import REGISTRY
from .session import PaperTradingSession

if TYPE_CHECKING:
    from ..portfolio import Portfolio

logger = logging.getLogger(__name__)

_CONFIG_FILE = Path(__file__).parent.parent / "config.yaml"


def _load_config() -> dict:
    if _CONFIG_FILE.exists():
        return yaml.safe_load(_CONFIG_FILE.read_text())
    return {}


class PaperTradingRunner:
    """Runs one daily cycle for a named paper trading session."""

    def __init__(self, session_id: str, config: dict | None = None):
        self.session = PaperTradingSession.load(session_id)
        self.config = config or _load_config()
        risk_cfg = self.config.get("risk", {})
        self.risk = RiskManager(
            max_position_pct=risk_cfg.get("max_position_pct", 0.20),
            max_open_positions=risk_cfg.get("max_open_positions", 10),
            max_drawdown_pct=risk_cfg.get("max_drawdown_pct", 0.20),
            stop_loss_pct=risk_cfg.get("stop_loss_pct", 0.08),
            take_profit_pct=risk_cfg.get("take_profit_pct", 0.20),
            commission_rate=self.session.commission_rate,
        )

    def run(self, dry_run: bool = False) -> dict:
        """Execute one daily paper trading cycle. Returns a summary dict."""
        if self.session.status != "active":
            logger.warning("Session '%s' is not active (status=%s)",
                           self.session.name, self.session.status)
            return {"status": "skipped", "reason": f"session {self.session.status}"}

        logger.info("=== Paper run: '%s' [%s] at %s ===",
                    self.session.name, self.session.strategy_name,
                    now_syd_iso())

        # 1. Fetch market data
        universe = self.session.universe
        stocks = [s for s in universe if "/" not in s]
        cryptos = [s for s in universe if "/" in s]
        data_cfg = self.config.get("data", {})
        lookback = data_cfg.get("stock_lookback_days", 300)

        data = fetch_universe(stocks, cryptos, days=lookback)
        if not data:
            logger.error("No market data fetched — aborting run")
            return {"status": "error", "reason": "no data"}

        prices: dict[str, float] = {
            sym: float(df["close"].iloc[-1]) for sym, df in data.items()
        }

        # 2. Build a lightweight portfolio-like object for RiskManager
        #    RiskManager expects a Portfolio; we create a thin adapter
        portfolio_adapter = _SessionPortfolioAdapter(self.session, prices)

        # Cast adapter to Portfolio: RiskManager only uses structural attributes
        # (positions, cash, peak_equity, total_equity) which adapter exposes.
        _pa = cast("Portfolio", portfolio_adapter)

        # 3. Check halt
        if self.risk.is_halted(_pa):
            logger.warning("Session halted due to drawdown")
            self.session.snapshot(prices)
            return {"status": "halted", "session": self.session.session_id}

        # 4. Stop-loss / take-profit exits
        exit_decisions = self.risk.check_exit_conditions(_pa, prices)
        if exit_decisions and not dry_run:
            for d in exit_decisions:
                if d.action in ("sell", "exit_stop_loss", "exit_take_profit"):
                    self.session.sell_all(d.symbol, prices.get(d.symbol, 0.0), d.reason)

        # 5. Strategy signals
        strategy_name = self.session.strategy_name
        if strategy_name not in REGISTRY:
            logger.error("Unknown strategy: %s", strategy_name)
            return {"status": "error", "reason": f"unknown strategy {strategy_name}"}

        strategy = REGISTRY[strategy_name]()
        signals = strategy.generate_signals(data)
        logger.info("Strategy '%s' generated %d signals", strategy_name, len(signals))

        executed = 0
        if not dry_run:
            # 6. Size and execute entries
            for sig in signals:
                if sig.symbol not in prices:
                    continue
                decision = self.risk.size_position(sig, cast("Portfolio", portfolio_adapter),
                                                   prices[sig.symbol])
                if decision.action == "buy" and decision.shares > 0:
                    ok = self.session.buy(decision.symbol, decision.shares,
                                          prices[decision.symbol], decision.reason)
                    if ok:
                        executed += 1
                        portfolio_adapter.refresh(self.session, prices)
                elif decision.action == "sell":
                    ok = self.session.sell_all(decision.symbol,
                                               prices.get(decision.symbol, 0.0),
                                               decision.reason)
                    if ok:
                        executed += 1

            # 7. Snapshot
            self.session.snapshot(prices)

        summary = self.session.get_summary(prices)
        logger.info("Run complete. Equity: %.2f %s (%.2f%%)",
                    summary.equity, summary.currency, summary.total_return_pct)

        return {
            "status": "ok" if not dry_run else "dry_run",
            "session_id": self.session.session_id,
            "strategy": strategy_name,
            "signals": len(signals),
            "executed_trades": executed,
            "equity": summary.equity,
            "currency": summary.currency,
            "total_return_pct": summary.total_return_pct,
            "cash": summary.cash,
            "num_positions": summary.num_positions,
            "positions": [asdict(p) for p in summary.positions],
        }


class _SessionPortfolioAdapter:
    """
    Thin shim so RiskManager can work with a PaperTradingSession.
    Mirrors the interface used in live_trader/portfolio.py.
    """

    def __init__(self, session: PaperTradingSession, prices: dict[str, float]):
        self._session = session
        self._prices = prices
        self._refresh()

    def _refresh(self) -> None:
        from quant_platform.core import database
        rows = database.get_manual_paper_positions(self._session.session_id)
        self.positions = {
            r["symbol"]: _FakePosition(r["symbol"], r["shares"], r["avg_cost"])
            for r in rows
        }
        self.cash = self._session.cash
        self.starting_capital = self._session.starting_capital

        equity = self.cash + sum(
            p.shares * self._prices.get(s, p.avg_cost)
            for s, p in self.positions.items()
        )
        history = database.get_paper_equity_history(self._session.session_id, days=365)
        self.peak_equity = max((h["equity"] for h in history), default=equity)
        self.peak_equity = max(self.peak_equity, equity)

    def refresh(self, session: PaperTradingSession, prices: dict[str, float]) -> None:
        self._session = session
        self._prices = prices
        self._refresh()

    @property
    def total_equity(self) -> float:
        return self.cash + sum(
            p.shares * self._prices.get(s, p.avg_cost)
            for s, p in self.positions.items()
        )

    def market_value(self, prices: dict[str, float]) -> float:
        return sum(p.shares * prices.get(s, p.avg_cost)
                   for s, p in self.positions.items())

    def total_equity_with_prices(self, prices: dict[str, float]) -> float:
        return self.cash + self.market_value(prices)


class _FakePosition:
    def __init__(self, symbol: str, shares: float, avg_cost: float):
        self.symbol = symbol
        self.shares = shares
        self.avg_cost = avg_cost
