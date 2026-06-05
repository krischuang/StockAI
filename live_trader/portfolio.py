"""Persistent portfolio tracker with JSON state storage."""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_FILE = Path(__file__).parent / "state" / "portfolio.json"


@dataclass
class Position:
    symbol: str
    shares: float
    avg_cost: float       # average cost basis per share
    opened_at: str        # ISO date string


@dataclass
class Trade:
    symbol: str
    action: str           # buy | sell
    shares: float
    price: float
    total: float          # net cash flow (negative for buys)
    commission: float
    reason: str
    timestamp: str


@dataclass
class PortfolioState:
    cash: float
    starting_capital: float
    peak_equity: float
    positions: dict[str, dict] = field(default_factory=dict)
    trades: list[dict] = field(default_factory=list)
    equity_history: list[dict] = field(default_factory=list)


class Portfolio:
    def __init__(self, starting_capital: float = 10_000.0, commission_rate: float = 0.001):
        self.commission_rate = commission_rate
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

        if STATE_FILE.exists():
            self._load()
            logger.info("Portfolio loaded from state file (equity: $%.2f)", self.total_equity)
        else:
            self.cash = starting_capital
            self.starting_capital = starting_capital
            self.peak_equity = starting_capital
            self.positions: dict[str, Position] = {}
            self.trades: list[Trade] = []
            self.equity_history: list[dict] = []
            logger.info("New portfolio initialized with $%.2f", starting_capital)

    # ------------------------------------------------------------------ #
    #  Properties
    # ------------------------------------------------------------------ #
    def market_value(self, prices: dict[str, float]) -> float:
        return sum(pos.shares * prices.get(sym, pos.avg_cost)
                   for sym, pos in self.positions.items() if pos.shares > 0)

    def total_equity_with_prices(self, prices: dict[str, float]) -> float:
        return self.cash + self.market_value(prices)

    @property
    def total_equity(self) -> float:
        """Cash + positions valued at cost (safe when no live prices available)."""
        return self.cash + sum(p.shares * p.avg_cost for p in self.positions.values())

    # ------------------------------------------------------------------ #
    #  Trade execution
    # ------------------------------------------------------------------ #
    def buy(self, symbol: str, shares: float, price: float, reason: str = "") -> Trade | None:
        commission = price * shares * self.commission_rate
        total_cost = price * shares + commission
        if total_cost > self.cash:
            logger.warning("Insufficient cash to buy %s: need $%.2f, have $%.2f",
                           symbol, total_cost, self.cash)
            return None

        self.cash -= total_cost
        if symbol in self.positions and self.positions[symbol].shares > 0:
            old = self.positions[symbol]
            new_shares = old.shares + shares
            new_avg = (old.shares * old.avg_cost + shares * price) / new_shares
            self.positions[symbol] = Position(symbol, new_shares, new_avg, old.opened_at)
        else:
            self.positions[symbol] = Position(symbol, shares, price, datetime.utcnow().date().isoformat())

        trade = Trade(symbol=symbol, action="buy", shares=shares, price=price,
                      total=-total_cost, commission=commission, reason=reason,
                      timestamp=datetime.utcnow().isoformat())
        self.trades.append(trade)
        logger.info("BUY  %-10s  %.4f shares @ $%.4f  (comm $%.2f)", symbol, shares, price, commission)
        return trade

    def sell(self, symbol: str, shares: float, price: float, reason: str = "") -> Trade | None:
        position = self.positions.get(symbol)
        if position is None or position.shares < shares:
            logger.warning("Cannot sell %s: insufficient shares", symbol)
            return None

        commission = price * shares * self.commission_rate
        proceeds = price * shares - commission
        self.cash += proceeds

        remaining = position.shares - shares
        if remaining < 0.0001:
            del self.positions[symbol]
        else:
            self.positions[symbol] = Position(symbol, remaining, position.avg_cost, position.opened_at)

        trade = Trade(symbol=symbol, action="sell", shares=shares, price=price,
                      total=proceeds, commission=commission, reason=reason,
                      timestamp=datetime.utcnow().isoformat())
        self.trades.append(trade)
        pnl = (price - position.avg_cost) * shares - commission
        logger.info("SELL %-10s  %.4f shares @ $%.4f  P&L $%.2f", symbol, shares, price, pnl)
        return trade

    # ------------------------------------------------------------------ #
    #  Snapshot & persistence
    # ------------------------------------------------------------------ #
    def snapshot(self, prices: dict[str, float]) -> None:
        """Record today's equity to history and update peak."""
        equity = self.total_equity_with_prices(prices)
        self.equity_history.append({
            "date": datetime.utcnow().date().isoformat(),
            "equity": round(equity, 2),
            "cash": round(self.cash, 2),
            "positions": len([p for p in self.positions.values() if p.shares > 0]),
        })
        if equity > self.peak_equity:
            self.peak_equity = equity
        self.save()

    def save(self) -> None:
        state = {
            "cash": self.cash,
            "starting_capital": self.starting_capital,
            "peak_equity": self.peak_equity,
            "positions": {s: asdict(p) for s, p in self.positions.items()},
            "trades": [asdict(t) for t in self.trades],
            "equity_history": self.equity_history,
        }
        STATE_FILE.write_text(json.dumps(state, indent=2))

    def _load(self) -> None:
        raw = json.loads(STATE_FILE.read_text())
        self.cash = raw["cash"]
        self.starting_capital = raw["starting_capital"]
        positions_loaded = {s: Position(**p) for s, p in raw.get("positions", {}).items()}
        cost_basis = sum(p.shares * p.avg_cost for p in positions_loaded.values())
        self.peak_equity = raw.get("peak_equity", raw["cash"] + cost_basis)
        self.positions = positions_loaded
        self.trades = [Trade(**t) for t in raw.get("trades", [])]
        self.equity_history = raw.get("equity_history", [])

    def reset(self) -> None:
        """Reset portfolio to starting state (for paper trading restarts)."""
        self.cash = self.starting_capital
        self.peak_equity = self.starting_capital
        self.positions = {}
        self.trades = []
        self.equity_history = []
        self.save()
        logger.info("Portfolio reset to $%.2f", self.starting_capital)

    def summary(self, prices: dict[str, float] | None = None) -> dict:
        equity = self.total_equity_with_prices(prices) if prices else self.total_equity
        total_return = (equity - self.starting_capital) / self.starting_capital
        drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 0
        open_pos = {s: {"shares": p.shares, "avg_cost": p.avg_cost, "current": prices.get(s) if prices else None}
                    for s, p in self.positions.items() if p.shares > 0}
        return {
            "equity": round(equity, 2),
            "cash": round(self.cash, 2),
            "starting_capital": self.starting_capital,
            "total_return_pct": round(total_return * 100, 2),
            "peak_equity": round(self.peak_equity, 2),
            "drawdown_pct": round(drawdown * 100, 2),
            "open_positions": open_pos,
            "total_trades": len(self.trades),
        }
