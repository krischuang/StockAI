"""
PaperTradingSession: named, multi-session paper trading with full DB persistence.

Each session has its own universe, strategy, starting capital, and currency.
State (positions, trades, equity history) is stored in platform.db via the
quant_platform database layer, so multiple sessions can run in parallel.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from quant_platform.core.timeutils import today_syd

logger = logging.getLogger(__name__)

# Resolve database path relative to project root
_PROJECT_ROOT = Path(__file__).parent.parent.parent
_DB_PATH = _PROJECT_ROOT / "quant_platform" / "state" / "platform.db"


def _db():
    """Lazy import + initialise database."""
    from quant_platform.core import database
    if not _DB_PATH.exists():
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        database.init(_DB_PATH)
    return database


@dataclass
class PositionSummary:
    symbol: str
    shares: float
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    opened_at: str


@dataclass
class SessionSummary:
    session_id: str
    name: str
    strategy_name: str
    currency: str
    starting_capital: float
    cash: float
    market_value: float
    equity: float
    total_return_pct: float
    unrealized_pnl: float
    realized_pnl: float
    num_positions: int
    num_trades: int
    positions: list[PositionSummary]
    status: str


class PaperTradingSession:
    """
    Manages one named paper trading session backed by platform.db.

    Usage:
        session = PaperTradingSession.create("My First Session",
                                             strategy_name="dual_momentum",
                                             universe=["SPY", "QQQ", "TLT"])
        # or load existing:
        session = PaperTradingSession.load(session_id)
    """

    def __init__(self, session_id: str, name: str, strategy_name: str,
                 universe: list[str], starting_capital: float, currency: str,
                 commission_rate: float, status: str):
        self.session_id = session_id
        self.name = name
        self.strategy_name = strategy_name
        self.universe = universe
        self.starting_capital = starting_capital
        self.currency = currency
        self.commission_rate = commission_rate
        self.status = status

        db = _db()
        # Cash is reconstructed from trade log
        self._cash = self._compute_cash(db)
        self._realized_pnl = self._compute_realized_pnl(db)

    # ------------------------------------------------------------------ #
    #  Factory methods
    # ------------------------------------------------------------------ #

    @classmethod
    def create(cls, name: str, strategy_name: str, universe: list[str],
               starting_capital: float = 1000.0, currency: str = "AUD",
               commission_rate: float = 0.001) -> "PaperTradingSession":
        db = _db()
        session_id = db.create_manual_paper_session(
            name=name,
            strategy_name=strategy_name,
            universe=universe,
            starting_capital=starting_capital,
            currency=currency,
            commission_rate=commission_rate,
        )
        logger.info("Created paper session '%s' (%s) with %.2f %s",
                    name, session_id[:8], starting_capital, currency)
        return cls(session_id, name, strategy_name, universe,
                   starting_capital, currency, commission_rate, "active")

    @classmethod
    def load(cls, session_id: str) -> "PaperTradingSession":
        db = _db()
        row = db.get_manual_paper_session(session_id)
        if row is None:
            raise ValueError(f"Session {session_id} not found")
        universe = row["universe"] if isinstance(row["universe"], list) else []
        return cls(
            session_id=row["id"],
            name=row["name"],
            strategy_name=row["strategy_name"],
            universe=universe,
            starting_capital=float(row["starting_capital"]),
            currency=row["currency"],
            commission_rate=float(row["commission_rate"]),
            status=row["status"],
        )

    # ------------------------------------------------------------------ #
    #  State reconstruction
    # ------------------------------------------------------------------ #

    def _compute_cash(self, db: object) -> float:
        """Recompute cash from trade history: start - buys + sells."""
        from quant_platform.core import database as _db_mod
        trades = _db_mod.get_manual_paper_trades(self.session_id, limit=10_000)
        cash = self.starting_capital
        for t in reversed(trades):  # oldest first
            if t["action"] == "buy":
                cash -= t["shares"] * t["price"] + t["commission"]
            elif t["action"] == "sell":
                cash += t["shares"] * t["price"] - t["commission"]
        return cash

    def _compute_realized_pnl(self, db: object) -> float:
        from quant_platform.core import database as _db_mod
        trades = _db_mod.get_manual_paper_trades(self.session_id, limit=10_000)
        return sum(t["pnl"] for t in trades if t["pnl"] is not None)

    # ------------------------------------------------------------------ #
    #  Trade execution
    # ------------------------------------------------------------------ #

    @property
    def cash(self) -> float:
        return self._cash

    def _get_positions_dict(self, db: object) -> dict[str, dict]:
        from quant_platform.core import database as _db_mod
        rows = _db_mod.get_manual_paper_positions(self.session_id)
        return {r["symbol"]: r for r in rows}

    def buy(self, symbol: str, shares: float, price: float,
            reason: str = "") -> bool:
        db = _db()
        commission = price * shares * self.commission_rate
        total_cost = price * shares + commission
        if total_cost > self._cash + 0.01:
            logger.warning("[%s] Insufficient cash to buy %s: need %.2f have %.2f",
                           self.name, symbol, total_cost, self._cash)
            return False

        positions = self._get_positions_dict(db)
        if symbol in positions:
            old = positions[symbol]
            new_shares = old["shares"] + shares
            new_avg = (old["shares"] * old["avg_cost"] + shares * price) / new_shares
            db.upsert_paper_position(self.session_id, symbol, new_shares,
                                     new_avg, old["opened_at"])
        else:
            db.upsert_paper_position(self.session_id, symbol, shares, price,
                                     today_syd().isoformat())

        db.log_paper_trade(self.session_id, symbol, "buy", shares, price,
                           commission, pnl=None, reason=reason)

        self._cash -= total_cost
        logger.info("[%s] BUY  %-8s %.4f @ %.4f  (comm %.2f)",
                    self.name, symbol, shares, price, commission)
        return True

    def sell(self, symbol: str, shares: float, price: float,
             reason: str = "") -> bool:
        db = _db()
        positions = self._get_positions_dict(db)
        if symbol not in positions or positions[symbol]["shares"] < shares - 1e-6:
            logger.warning("[%s] Cannot sell %s: insufficient shares", self.name, symbol)
            return False

        pos = positions[symbol]
        commission = price * shares * self.commission_rate
        proceeds = price * shares - commission
        pnl = (price - pos["avg_cost"]) * shares - commission

        remaining = pos["shares"] - shares
        db.upsert_paper_position(self.session_id, symbol, remaining,
                                 pos["avg_cost"], pos["opened_at"])
        db.log_paper_trade(self.session_id, symbol, "sell", shares, price,
                           commission, pnl=pnl, reason=reason)

        self._cash += proceeds
        self._realized_pnl += pnl
        logger.info("[%s] SELL %-8s %.4f @ %.4f  P&L %.2f",
                    self.name, symbol, shares, price, pnl)
        return True

    def sell_all(self, symbol: str, price: float, reason: str = "") -> bool:
        db = _db()
        positions = self._get_positions_dict(db)
        if symbol not in positions:
            return False
        return self.sell(symbol, positions[symbol]["shares"], price, reason)

    # ------------------------------------------------------------------ #
    #  Snapshot & summary
    # ------------------------------------------------------------------ #

    def snapshot(self, prices: dict[str, float]) -> None:
        """Record today's equity. Call once per daily cycle."""
        db = _db()
        summary = self.get_summary(prices)
        db.save_paper_equity(
            session_id=self.session_id,
            date=today_syd().isoformat(),
            equity=summary.equity,
            cash=summary.cash,
            num_positions=summary.num_positions,
            unrealized_pnl=summary.unrealized_pnl,
            realized_pnl=summary.realized_pnl,
        )

    def get_summary(self, prices: dict[str, float]) -> SessionSummary:
        db = _db()
        raw_positions = db.get_manual_paper_positions(self.session_id)

        pos_summaries: list[PositionSummary] = []
        market_value = 0.0
        unrealized_pnl = 0.0

        for p in raw_positions:
            sym = p["symbol"]
            shares = float(p["shares"])
            avg_cost = float(p["avg_cost"])
            curr_price = prices.get(sym, avg_cost)
            mv = shares * curr_price
            upnl = (curr_price - avg_cost) * shares
            upnl_pct = (curr_price - avg_cost) / avg_cost * 100 if avg_cost > 0 else 0.0
            market_value += mv
            unrealized_pnl += upnl
            pos_summaries.append(PositionSummary(
                symbol=sym,
                shares=shares,
                avg_cost=avg_cost,
                current_price=curr_price,
                market_value=round(mv, 2),
                unrealized_pnl=round(upnl, 2),
                unrealized_pnl_pct=round(upnl_pct, 2),
                opened_at=p["opened_at"],
            ))

        equity = self._cash + market_value
        total_return_pct = (equity - self.starting_capital) / self.starting_capital * 100

        trades = db.get_manual_paper_trades(self.session_id, limit=10_000)

        return SessionSummary(
            session_id=self.session_id,
            name=self.name,
            strategy_name=self.strategy_name,
            currency=self.currency,
            starting_capital=self.starting_capital,
            cash=round(self._cash, 2),
            market_value=round(market_value, 2),
            equity=round(equity, 2),
            total_return_pct=round(total_return_pct, 2),
            unrealized_pnl=round(unrealized_pnl, 2),
            realized_pnl=round(self._realized_pnl, 2),
            num_positions=len(pos_summaries),
            num_trades=len(trades),
            positions=pos_summaries,
            status=self.status,
        )

    def close(self) -> None:
        """Mark session as closed (does not liquidate positions)."""
        _db().close_paper_session(self.session_id)
        self.status = "closed"
        logger.info("Paper session '%s' closed", self.name)
