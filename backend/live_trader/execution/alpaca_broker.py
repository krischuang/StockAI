"""
Alpaca broker stub — replace PaperBroker with this once you have API keys.

Setup:
    pip install alpaca-trade-api
    Set env vars: ALPACA_API_KEY, ALPACA_SECRET_KEY
    For paper trading, use base_url="https://paper-api.alpaca.markets"
"""

import logging
import os

from ..portfolio import Portfolio
from ..risk.manager import RiskDecision

logger = logging.getLogger(__name__)


class AlpacaBroker:
    def __init__(self, portfolio: Portfolio, paper: bool = True):
        try:
            import alpaca_trade_api as tradeapi
        except ImportError as exc:
            raise ImportError("Run: pip install alpaca-trade-api") from exc

        base_url = "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"
        self.api = tradeapi.REST(
            key_id=os.environ["ALPACA_API_KEY"],
            secret_key=os.environ["ALPACA_SECRET_KEY"],
            base_url=base_url,
        )
        self.portfolio = portfolio
        logger.info("Alpaca broker initialized (%s)", "paper" if paper else "LIVE")

    def execute(self, decision: RiskDecision, prices: dict[str, float]) -> bool:
        if decision.action == "buy" and decision.shares > 0:
            price = prices.get(decision.symbol)
            if not price:
                logger.error("No price for %s — skipping buy to avoid zero-cost position", decision.symbol)
                return False
            self.api.submit_order(
                symbol=decision.symbol,
                qty=decision.shares,
                side="buy",
                type="market",
                time_in_force="day",
            )
            self.portfolio.buy(decision.symbol, decision.shares, price, decision.reason)
            return True
        elif decision.action in ("sell", "exit_stop_loss", "exit_take_profit") and decision.shares > 0:
            price = prices.get(decision.symbol)
            if not price:
                logger.error("No price for %s — skipping sell", decision.symbol)
                return False
            self.api.submit_order(
                symbol=decision.symbol,
                qty=decision.shares,
                side="sell",
                type="market",
                time_in_force="day",
            )
            self.portfolio.sell(decision.symbol, decision.shares, price, decision.reason)
            return True
        return False

    def execute_many(self, decisions: list[RiskDecision], prices: dict[str, float]) -> int:
        count = 0
        exits = [d for d in decisions if d.action != "buy"]
        entries = [d for d in decisions if d.action == "buy"]
        for d in exits + entries:
            if self.execute(d, prices):
                count += 1
        return count
