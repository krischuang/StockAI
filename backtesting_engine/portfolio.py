"""
portfolio.py
Tracks cash, positions, and trade history throughout the backtest.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Trade:
    """Represents a single completed round-trip trade (buy → sell)."""
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int
    pnl: float          # profit or loss in dollars
    return_pct: float   # percentage return for this trade


class Portfolio:
    """
    Holds state for cash, open position, and completed trades.
    Also tracks daily portfolio value for the equity curve.
    """

    def __init__(self, initial_capital: float, commission: float, slippage: float):
        self.initial_capital = initial_capital
        self.commission = commission      # fraction of trade value, e.g. 0.001 = 0.1%
        self.slippage = slippage          # fraction applied to execution price, e.g. 0.001

        self.cash = initial_capital
        self.shares_held = 0
        self.entry_price = 0.0
        self.entry_date = None

        self.trades: List[Trade] = []
        self.equity_curve: List[dict] = []  # one row per day: {date, portfolio_value}

    # ------------------------------------------------------------------
    # Execution helpers
    # ------------------------------------------------------------------

    def _buy_price(self, price: float) -> float:
        """Apply slippage on a buy (we pay slightly more)."""
        return price * (1 + self.slippage)

    def _sell_price(self, price: float) -> float:
        """Apply slippage on a sell (we receive slightly less)."""
        return price * (1 - self.slippage)

    def _commission_cost(self, trade_value: float) -> float:
        return trade_value * self.commission

    # ------------------------------------------------------------------
    # Trade execution
    # ------------------------------------------------------------------

    def buy(self, date, price: float, position_size: float):
        """
        Open a long position.
        position_size: fraction of current cash to invest, e.g. 1.0 = all-in.
        """
        exec_price = self._buy_price(price)
        invest_amount = self.cash * position_size
        commission_cost = self._commission_cost(invest_amount)
        invest_after_commission = invest_amount - commission_cost

        self.shares_held = int(invest_after_commission / exec_price)
        if self.shares_held == 0:
            return  # not enough cash to buy even one share

        cost = self.shares_held * exec_price + commission_cost
        self.cash -= cost
        self.entry_price = exec_price
        self.entry_date = date

    def sell(self, date, price: float):
        """
        Close the current long position.
        Records the completed trade in self.trades.
        """
        if self.shares_held == 0:
            return  # nothing to sell

        exec_price = self._sell_price(price)
        gross_proceeds = self.shares_held * exec_price
        commission_cost = self._commission_cost(gross_proceeds)
        net_proceeds = gross_proceeds - commission_cost

        self.cash += net_proceeds

        # Calculate P&L for this trade
        cost_basis = self.shares_held * self.entry_price
        pnl = net_proceeds - cost_basis
        return_pct = pnl / cost_basis * 100 if cost_basis > 0 else 0.0

        trade = Trade(
            entry_date=str(self.entry_date),
            exit_date=str(date),
            entry_price=round(self.entry_price, 4),
            exit_price=round(exec_price, 4),
            shares=self.shares_held,
            pnl=round(pnl, 2),
            return_pct=round(return_pct, 4),
        )
        self.trades.append(trade)

        # Reset position
        self.shares_held = 0
        self.entry_price = 0.0
        self.entry_date = None

    # ------------------------------------------------------------------
    # Portfolio value
    # ------------------------------------------------------------------

    def record_value(self, date, current_price: float):
        """Snapshot today's total portfolio value (cash + open position market value)."""
        position_value = self.shares_held * current_price
        total_value = self.cash + position_value
        self.equity_curve.append({"date": str(date), "portfolio_value": round(total_value, 2)})

    def current_value(self, current_price: float) -> float:
        return self.cash + self.shares_held * current_price

    @property
    def in_position(self) -> bool:
        return self.shares_held > 0
