"""Paper broker: simulates order execution with realistic fills."""

import logging

from ..portfolio import Portfolio
from ..risk.manager import RiskDecision

logger = logging.getLogger(__name__)


class PaperBroker:
    """
    Simulates a broker. Orders fill at the current close price
    (next open in a real daily system — acceptable approximation for paper trading).
    """

    def __init__(self, portfolio: Portfolio):
        self.portfolio = portfolio

    def execute(self, decision: RiskDecision, prices: dict[str, float]) -> bool:
        """Execute a RiskDecision. Returns True if a trade was made."""
        price = prices.get(decision.symbol)
        if price is None:
            logger.warning("No price for %s — skipping order", decision.symbol)
            return False

        if decision.action in ("buy",):
            trade = self.portfolio.buy(decision.symbol, decision.shares, price, decision.reason)
            return trade is not None

        if decision.action in ("sell", "exit_stop_loss", "exit_take_profit"):
            trade = self.portfolio.sell(decision.symbol, decision.shares, price, decision.reason)
            return trade is not None

        return False

    def execute_many(self, decisions: list[RiskDecision], prices: dict[str, float]) -> int:
        """Execute a list of decisions. Returns count of executed trades."""
        count = 0
        # Process exits first, then entries (free up cash before buying)
        exits = [d for d in decisions if d.action != "buy"]
        entries = [d for d in decisions if d.action == "buy"]
        for d in exits + entries:
            if self.execute(d, prices):
                count += 1
        return count
