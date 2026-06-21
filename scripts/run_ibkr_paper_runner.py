#!/usr/bin/env python3
"""
Continuous IBKR Paper Trading Runner.

Runs a recurring loop:
  market data → strategy signal → ExecutionService → IBKRPaperBrokerAdapter
  → execution audit → position tracking → PnL snapshot → heartbeat

All orders go through ExecutionService with SafetyGuardrails enforced.
The kill switch is checked at the top of every iteration.
No live IBKR account is ever used.

Usage
─────
  python scripts/run_ibkr_paper_runner.py

Configuration (env vars)
────────────────────────
  IBKR_GATEWAY_URL          IBKR Client Portal Gateway URL (default: https://localhost:5000)
  IBKR_ACCOUNT_ID           Paper account ID (must start with DU)
  IBKR_RUNNER_SYMBOLS       Comma-separated symbols, e.g. AAPL,SPY,QQQ (default: AAPL,SPY)
  IBKR_RUNNER_INTERVAL      Seconds between iterations (default: 60)
  IBKR_RUNNER_ID            Runner instance name for heartbeat key (default: paper_runner_1)
  IBKR_RUNNER_DB_PATH       SQLite DB path (default: quant_platform.db)
  IBKR_RUNNER_STRATEGY      Signal strategy: ma_crossover | rsi | momentum
                                (default: ma_crossover)
  IBKR_RUNNER_MAX_ITERS     Stop after N iterations (0 = run forever; default: 0)

Safety guarantees
─────────────────
- Only IBKRPaperBrokerAdapter is instantiated — live adapter is never used
- Kill switch checked before every iteration
- All orders submitted via ExecutionService with SafetyGuardrails
- Runner records heartbeat on every tick (success or error)
- Account must start with DU — blocked at adapter level otherwise
"""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from quant_platform.core import database
from quant_platform.execution.adapters import ExecutionService, IBKRPaperBrokerAdapter
from quant_platform.execution.brokers.ibkr import load_secrets
from quant_platform.execution.safety import SafetyConfig, kill_switch_active
from quant_platform.execution.modes import TradingMode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ibkr_paper_runner")

# ── Configuration ─────────────────────────────────────────────────────────────

SYMBOLS     = [s.strip().upper() for s in os.environ.get("IBKR_RUNNER_SYMBOLS", "AAPL,SPY").split(",") if s.strip()]
INTERVAL    = int(os.environ.get("IBKR_RUNNER_INTERVAL", "60"))
RUNNER_ID   = os.environ.get("IBKR_RUNNER_ID", "paper_runner_1")
DB_PATH     = os.environ.get("IBKR_RUNNER_DB_PATH", "quant_platform.db")
STRATEGY    = os.environ.get("IBKR_RUNNER_STRATEGY", "ma_crossover").lower()
MAX_ITERS   = int(os.environ.get("IBKR_RUNNER_MAX_ITERS", "0"))

# MA crossover windows
MA_SHORT_WINDOW = 10
MA_LONG_WINDOW  = 50
MAX_HISTORY     = max(MA_LONG_WINDOW + 10, 100)

# ── Signal generators ─────────────────────────────────────────────────────────

def _signal_ma_crossover(symbol: str, history: list[float]) -> str | None:
    """Simple MA crossover: short > long → buy, short < long → sell."""
    if len(history) < MA_LONG_WINDOW:
        return None
    ma_short = sum(history[-MA_SHORT_WINDOW:]) / MA_SHORT_WINDOW
    ma_long  = sum(history[-MA_LONG_WINDOW:])  / MA_LONG_WINDOW
    if ma_short > ma_long * 1.001:
        return "buy"
    if ma_short < ma_long * 0.999:
        return "sell"
    return None


def _signal_rsi(symbol: str, history: list[float], period: int = 14) -> str | None:
    """RSI mean reversion: RSI < 30 → buy, RSI > 70 → sell."""
    if len(history) < period + 1:
        return None
    gains, losses = [], []
    for i in range(-period, 0):
        diff = history[i] - history[i - 1]
        (gains if diff > 0 else losses).append(abs(diff))
    avg_gain = sum(gains) / period if gains else 0.0
    avg_loss = sum(losses) / period if losses else 1e-9
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    if rsi < 30:
        return "buy"
    if rsi > 70:
        return "sell"
    return None


def _signal_momentum(symbol: str, history: list[float], lookback: int = 20) -> str | None:
    """Simple momentum: buy if up >2% over lookback, sell if down >2%."""
    if len(history) < lookback + 1:
        return None
    ret = (history[-1] - history[-lookback]) / history[-lookback]
    if ret > 0.02:
        return "buy"
    if ret < -0.02:
        return "sell"
    return None


def get_signal(symbol: str, history: list[float]) -> str | None:
    if STRATEGY == "rsi":
        return _signal_rsi(symbol, history)
    if STRATEGY == "momentum":
        return _signal_momentum(symbol, history)
    return _signal_ma_crossover(symbol, history)


# ── Main runner ───────────────────────────────────────────────────────────────

_running = True


def _handle_sigterm(signum, frame):
    global _running
    logger.info("Received signal %d — shutting down gracefully", signum)
    _running = False


def main() -> None:
    global _running

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    # ── Initialise DB ─────────────────────────────────────────────────────────
    database.init(DB_PATH)
    logger.info("DB initialised: %s", DB_PATH)

    # ── Validate account ──────────────────────────────────────────────────────
    secrets = load_secrets()
    try:
        secrets.validate()
    except ValueError as exc:
        logger.error("IBKR not configured: %s", exc)
        sys.exit(1)

    account_id = secrets.account_id
    if not account_id.upper().startswith("DU"):
        logger.error(
            "ACCOUNT SAFETY: '%s' is not a paper account (must start with DU). Aborting.",
            account_id,
        )
        sys.exit(1)

    logger.info("Paper runner starting — account=%s, symbols=%s, strategy=%s, interval=%ds",
                account_id, SYMBOLS, STRATEGY, INTERVAL)

    # ── Initialise adapter + service ──────────────────────────────────────────
    adapter = IBKRPaperBrokerAdapter(secrets=secrets)
    svc = ExecutionService(
        adapter,
        safety_config=SafetyConfig(
            enforce_for_modes=[TradingMode.PAPER, TradingMode.SHADOW, TradingMode.LIVE],
            market_hours_check=False,
        ),
    )

    price_history: dict[str, list[float]] = {sym: [] for sym in SYMBOLS}
    iteration = 0

    try:
        while _running:
            if MAX_ITERS > 0 and iteration >= MAX_ITERS:
                logger.info("Reached max_iters=%d — stopping", MAX_ITERS)
                break

            iteration += 1
            logger.info("── Iteration %d ──", iteration)

            # ── Kill switch check ─────────────────────────────────────────────
            if kill_switch_active():
                logger.warning("Kill switch is ACTIVE — skipping iteration")
                database.save_paper_runner_heartbeat(
                    runner_id=RUNNER_ID,
                    status="kill_switch_active",
                    last_error="",
                    positions="{}",
                    pnl_snapshot=0.0,
                    signals="[]",
                )
                time.sleep(INTERVAL)
                continue

            signals_emitted: list[dict] = []
            last_error = ""

            try:
                # ── Fetch prices ──────────────────────────────────────────────
                prices: dict[str, float] = {}
                for sym in SYMBOLS:
                    try:
                        price = adapter.get_latest_price(sym)
                        if price and price > 0:
                            prices[sym] = price
                            price_history[sym].append(price)
                            if len(price_history[sym]) > MAX_HISTORY:
                                price_history[sym].pop(0)
                    except Exception as exc:
                        logger.warning("Price fetch failed for %s: %s", sym, exc)

                adapter.update_prices(prices)

                # ── Generate signals + submit orders ──────────────────────────
                for sym, price in prices.items():
                    action = get_signal(sym, price_history[sym])
                    if not action:
                        continue

                    logger.info("Signal: %s %s @ %.2f", action.upper(), sym, price)
                    signals_emitted.append({"symbol": sym, "action": action, "price": price})

                    result = svc.submit(
                        symbol=sym,
                        side=action,
                        quantity=1,
                        price=price,
                        strategy_id=f"{RUNNER_ID}_{STRATEGY}",
                    )
                    if result.safety.approved:
                        logger.info("Order submitted: %s %s → %s (order_id=%s)",
                                    action, sym, result.order.status, result.order.order_id)
                    else:
                        logger.warning("Order rejected by safety: %s", result.safety.rejection_reason)

                # ── Record heartbeat ──────────────────────────────────────────
                positions_raw: dict[str, float] = {}
                pnl_snapshot = 0.0
                try:
                    pos_list = adapter.get_all_positions()
                    positions_raw = {p.symbol: p.quantity for p in pos_list}
                    account = adapter.get_account()
                    pnl_snapshot = account.equity
                except Exception as exc:
                    logger.warning("Could not fetch positions/account: %s", exc)

                database.save_paper_runner_heartbeat(
                    runner_id=RUNNER_ID,
                    status="running",
                    last_error="",
                    positions=json.dumps(positions_raw),
                    pnl_snapshot=pnl_snapshot,
                    signals=json.dumps(signals_emitted),
                )
                logger.info("Heartbeat saved — equity=%.2f, signals=%d",
                            pnl_snapshot, len(signals_emitted))

            except Exception as exc:
                last_error = str(exc)
                logger.error("Runner iteration error: %s", exc, exc_info=True)
                database.save_paper_runner_heartbeat(
                    runner_id=RUNNER_ID,
                    status="error",
                    last_error=last_error,
                    positions="{}",
                    pnl_snapshot=0.0,
                    signals="[]",
                )

            if _running:
                time.sleep(INTERVAL)

    finally:
        logger.info("Runner shutting down — closing adapter")
        adapter.close()
        database.save_paper_runner_heartbeat(
            runner_id=RUNNER_ID,
            status="stopped",
            last_error="",
            positions="{}",
            pnl_snapshot=0.0,
            signals="[]",
        )
        logger.info("Runner stopped cleanly")


if __name__ == "__main__":
    main()
