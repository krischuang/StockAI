#!/usr/bin/env python3
"""
Entry point for the live trading system.

Usage:
    python -m live_trader.main                  # run one cycle now
    python -m live_trader.main --dry-run        # simulate without executing trades
    python -m live_trader.main --schedule       # run daily at the time set in config.yaml
    python -m live_trader.main --status         # print current portfolio status
    python -m live_trader.main --reset          # reset paper portfolio to starting capital
"""

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("live_trader")


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated quant trading system")
    parser.add_argument("--dry-run", action="store_true", help="Generate signals but don't execute trades")
    parser.add_argument("--schedule", action="store_true", help="Run daily at configured time (blocking)")
    parser.add_argument("--status", action="store_true", help="Print portfolio status and exit")
    parser.add_argument("--reset", action="store_true", help="Reset paper portfolio to starting capital")
    args = parser.parse_args()

    # Lazy imports to avoid slow startup when just checking --help
    from live_trader.runner import run_once, load_config
    from live_trader.portfolio import Portfolio

    if args.reset:
        cfg = load_config()
        p = Portfolio(starting_capital=cfg["risk"]["starting_capital"])
        confirm = input(f"Reset portfolio to ${cfg['risk']['starting_capital']:,.2f}? [y/N] ")
        if confirm.strip().lower() == "y":
            p.reset()
            print("Portfolio reset.")
        else:
            print("Cancelled.")
        return

    if args.status:
        from live_trader.data import fetch_universe
        cfg = load_config()
        p = Portfolio(starting_capital=cfg["risk"]["starting_capital"])
        data = fetch_universe(cfg["universe"]["stocks"], cfg["universe"]["crypto"],
                              days=5, exchange_id=cfg["data"]["crypto_exchange"])
        prices = {sym: float(df["close"].iloc[-1]) for sym, df in data.items()}
        s = p.summary(prices)
        print("\n--- Portfolio Status ---")
        for k, v in s.items():
            if k != "open_positions":
                print(f"  {k:<22}: {v}")
        if s["open_positions"]:
            print("  Open positions:")
            for sym, pos in s["open_positions"].items():
                print(f"    {sym}: {pos}")
        return

    if args.schedule:
        cfg = load_config()
        run_time_str = cfg["trading"]["run_time"]
        run_hour, run_minute = map(int, run_time_str.split(":"))
        logger.info("Scheduler started — will run daily at %s UTC", run_time_str)
        while True:
            now = datetime.now(tz=timezone.utc)
            if now.hour == run_hour and now.minute == run_minute:
                try:
                    run_once(dry_run=args.dry_run)
                except Exception as e:
                    logger.error("Run failed: %s", e, exc_info=True)
                time.sleep(61)  # avoid double-firing within the same minute
            else:
                time.sleep(30)
        return

    # Default: single run
    run_once(dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
