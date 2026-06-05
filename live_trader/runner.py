"""Daily trading runner: fetch data → generate signals → apply risk → execute → report."""

import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

from . import cache as redis_cache
from .data import fetch_universe
from .execution.paper_broker import PaperBroker
from .portfolio import Portfolio
from .reporter import generate_report
from . import cache as redis_cache
from .risk import RiskManager
from .strategies import REGISTRY

logger = logging.getLogger(__name__)
CONFIG_FILE = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_FILE.read_text())


def run_once(dry_run: bool = False) -> dict:
    """Execute one full trading cycle. Returns summary dict."""
    cfg = load_config()
    logger.info("=== Daily trading run started at %s ===", datetime.utcnow().isoformat())

    # 1. Fetch market data
    stocks = cfg["universe"]["stocks"]
    cryptos = cfg["universe"]["crypto"]
    lookback = cfg["data"]["stock_lookback_days"]
    exchange_id = cfg["data"]["crypto_exchange"]

    logger.info("Fetching data for %d stocks + %d crypto symbols...", len(stocks), len(cryptos))
    data = fetch_universe(stocks, cryptos, days=lookback, exchange_id=exchange_id)
    if not data:
        logger.error("No data fetched — aborting run")
        return {}

    # Latest close prices for each symbol
    prices: dict[str, float] = {sym: float(df["close"].iloc[-1]) for sym, df in data.items()}
    logger.info("Data ready for %d symbols", len(prices))
    redis_cache.push_prices(prices)

    # 2. Load portfolio & risk manager
    risk_cfg = cfg["risk"]
    portfolio = Portfolio(
        starting_capital=risk_cfg["starting_capital"],
        commission_rate=risk_cfg["commission_rate"],
    )
    risk = RiskManager(
        max_position_pct=risk_cfg["max_position_pct"],
        max_open_positions=risk_cfg["max_open_positions"],
        max_drawdown_pct=risk_cfg["max_drawdown_pct"],
        stop_loss_pct=risk_cfg["stop_loss_pct"],
        take_profit_pct=risk_cfg["take_profit_pct"],
        commission_rate=risk_cfg["commission_rate"],
    )

    # 3. Check halt condition
    if risk.is_halted(portfolio):
        logger.warning("Trading halted due to excessive drawdown.")
        summary = portfolio.summary(prices)
        generate_report(summary, [], [], datetime.utcnow())
        return summary

    # 4. Check stop-loss / take-profit on existing positions
    exit_decisions = risk.check_exit_conditions(portfolio, prices)
    if exit_decisions:
        logger.info("%d exit decisions from stop-loss/take-profit checks", len(exit_decisions))

    # 5. Run strategy to generate new signals
    strategy_name = cfg["strategy"]["active"]
    strategy_params = cfg["strategy"].get(strategy_name, {})
    if strategy_name not in REGISTRY:
        logger.error("Unknown strategy: %s", strategy_name)
        sys.exit(1)
    strategy = REGISTRY[strategy_name](**strategy_params)
    signals = strategy.generate_signals(data)
    logger.info("Strategy '%s' generated %d signals", strategy_name, len(signals))
    redis_cache.push_signals(signals, strategy_name)

    # 6. Size positions via risk manager
    entry_decisions = [risk.size_position(s, portfolio, prices[s.symbol])
                       for s in signals if s.symbol in prices]
    actionable = [d for d in entry_decisions if d.action != "hold"]

    all_decisions = exit_decisions + actionable
    logger.info("%d total decisions (%d exits, %d entries)",
                len(all_decisions), len(exit_decisions), len(actionable))

    # 7. Execute (paper or live)
    if not dry_run:
        broker = PaperBroker(portfolio)
        executed = broker.execute_many(all_decisions, prices)
        logger.info("Executed %d trades", executed)
        redis_cache.push_trades(all_decisions, executed)
    else:
        logger.info("[DRY RUN] Would execute %d trades", len(all_decisions))

    # 8. Snapshot portfolio equity
    portfolio.snapshot(prices)

    # 9. Report
    summary = portfolio.summary(prices)
    generate_report(summary, all_decisions, signals, datetime.utcnow())

    logger.info("=== Run complete. Equity: $%.2f (%.2f%%) ===",
                summary["equity"], summary["total_return_pct"])
    return summary
