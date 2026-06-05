"""Risk management: position sizing, drawdown limits, stop-loss/take-profit checks."""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..portfolio import Portfolio
    from ..strategies.base import Signal

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    symbol: str
    action: str           # buy | sell | hold | exit_stop_loss | exit_take_profit
    shares: float
    reason: str


class RiskManager:
    def __init__(
        self,
        max_position_pct: float = 0.20,
        max_open_positions: int = 5,
        max_drawdown_pct: float = 0.15,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.15,
        commission_rate: float = 0.001,
    ):
        self.max_position_pct = max_position_pct
        self.max_open_positions = max_open_positions
        self.max_drawdown_pct = max_drawdown_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.commission_rate = commission_rate

    def is_halted(self, portfolio: "Portfolio") -> bool:
        """Return True if portfolio drawdown exceeds the halt threshold."""
        peak = portfolio.peak_equity
        current = portfolio.total_equity
        if peak <= 0:
            return False
        drawdown = (peak - current) / peak
        if drawdown >= self.max_drawdown_pct:
            logger.warning("TRADING HALTED: drawdown %.1f%% exceeds limit %.1f%%",
                           drawdown * 100, self.max_drawdown_pct * 100)
            return True
        return False

    def check_exit_conditions(self, portfolio: "Portfolio", prices: dict[str, float]) -> list[RiskDecision]:
        """Generate exit signals for stop-loss and take-profit on open positions."""
        decisions = []
        for symbol, position in portfolio.positions.items():
            price = prices.get(symbol)
            if price is None or position.shares <= 0:
                continue
            ret = (price - position.avg_cost) / position.avg_cost
            if ret <= -self.stop_loss_pct:
                decisions.append(RiskDecision(
                    symbol=symbol, action="exit_stop_loss",
                    shares=position.shares,
                    reason=f"Stop-loss triggered: {ret:.1%} loss (limit -{self.stop_loss_pct:.0%})"
                ))
            elif ret >= self.take_profit_pct:
                decisions.append(RiskDecision(
                    symbol=symbol, action="exit_take_profit",
                    shares=position.shares,
                    reason=f"Take-profit triggered: {ret:.1%} gain (target +{self.take_profit_pct:.0%})"
                ))
        return decisions

    def size_position(self, signal: "Signal", portfolio: "Portfolio", price: float) -> RiskDecision:
        """Convert a strategy signal into a concrete share count respecting risk limits."""
        total_equity = portfolio.total_equity

        if signal.action == "buy":
            open_count = len([p for p in portfolio.positions.values() if p.shares > 0])
            if open_count >= self.max_open_positions:
                return RiskDecision(symbol=signal.symbol, action="hold", shares=0,
                                    reason=f"Max open positions ({self.max_open_positions}) reached")
            if signal.symbol in portfolio.positions and portfolio.positions[signal.symbol].shares > 0:
                return RiskDecision(symbol=signal.symbol, action="hold", shares=0,
                                    reason="Already holding position")

            max_dollar = total_equity * self.max_position_pct * min(signal.strength, 1.0)
            cost_per_share = price * (1 + self.commission_rate)
            shares = max_dollar / cost_per_share
            shares = max(0, shares)
            if portfolio.cash < shares * cost_per_share:
                shares = portfolio.cash / cost_per_share * 0.99  # leave 1% buffer

            if shares < 0.001:
                return RiskDecision(symbol=signal.symbol, action="hold", shares=0,
                                    reason="Insufficient cash for position")

            return RiskDecision(symbol=signal.symbol, action="buy", shares=round(shares, 6),
                                reason=signal.reason)

        elif signal.action == "sell":
            position = portfolio.positions.get(signal.symbol)
            if position is None or position.shares <= 0:
                return RiskDecision(symbol=signal.symbol, action="hold", shares=0,
                                    reason="No position to sell")
            return RiskDecision(symbol=signal.symbol, action="sell", shares=position.shares,
                                reason=signal.reason)

        return RiskDecision(symbol=signal.symbol, action="hold", shares=0, reason="Hold signal")
