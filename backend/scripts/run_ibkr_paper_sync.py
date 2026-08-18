#!/usr/bin/env python3
"""
IBKR Paper Sync Runner (Phase 4.8).

A recurring, read-only loop that keeps the local database in sync with the
IBKR paper account: account equity/cash, positions, and open-order status.
It never generates a signal and never places an order — that happens inside
the autonomous pipeline's ibkr_paper_order_generation / ibkr_paper_order_submission
steps. Because this script is sync-only, it is safe to run as frequently as
desired (every 1-5 minutes during market hours, per the operational spec).

Usage
─────
  python scripts/run_ibkr_paper_sync.py

Configuration (env vars)
────────────────────────
  IBKR_GATEWAY_URL           IBKR Client Portal Gateway URL (default: https://localhost:5001)
  IBKR_ACCOUNT_ID            Paper account ID (must start with DU)
  IBKR_SYNC_INTERVAL_SECONDS Seconds between sync passes (default: 120)
  IBKR_RUNNER_DB_PATH        SQLite DB path (default: quant_platform.db)
  IBKR_SYNC_MAX_ITERS        Stop after N iterations (0 = run forever; default: 0)

Safety guarantees
─────────────────
- Only IBKRPaperBrokerAdapter is instantiated — the live adapter is never used
- Account must start with DU — validated at startup, same as run_ibkr_paper_runner.py
- Read-only against IBKR: no order is ever placed by this process
- Records a heartbeat (runner_id="ibkr_paper_sync") on every pass, success or error
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from quant_platform.core import database
from quant_platform.execution import ibkr_paper_pipeline
from quant_platform.execution.adapters import IBKRPaperBrokerAdapter
from quant_platform.execution.brokers.ibkr import load_secrets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ibkr_paper_sync")

INTERVAL   = int(os.environ.get("IBKR_SYNC_INTERVAL_SECONDS", "120"))
RUNNER_ID  = "ibkr_paper_sync"
DB_PATH    = os.environ.get("IBKR_RUNNER_DB_PATH", "quant_platform.db")
MAX_ITERS  = int(os.environ.get("IBKR_SYNC_MAX_ITERS", "0"))

_running = True


def _handle_sigterm(signum, frame):
    global _running
    logger.info("Received signal %d — shutting down gracefully", signum)
    _running = False


def main() -> None:
    global _running

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    database.init(DB_PATH)
    logger.info("DB initialised: %s", DB_PATH)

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

    logger.info("IBKR paper sync starting — account=%s, interval=%ds", account_id, INTERVAL)
    adapter = IBKRPaperBrokerAdapter(secrets=secrets)
    iteration = 0

    try:
        while _running:
            if MAX_ITERS > 0 and iteration >= MAX_ITERS:
                logger.info("Reached max_iters=%d — stopping", MAX_ITERS)
                break
            iteration += 1

            try:
                result = ibkr_paper_pipeline.run_sync(adapter)
                if result.get("synced"):
                    logger.info(
                        "Sync ok — equity=%.2f cash=%.2f positions=%d orders_updated=%d",
                        result.get("equity", 0), result.get("cash", 0),
                        result.get("positions", 0), result.get("orders_updated", 0),
                    )
                    database.save_paper_runner_heartbeat(
                        runner_id=RUNNER_ID, status="running", last_error="",
                        positions="{}", pnl_snapshot=result.get("equity", 0.0), signals="[]",
                    )
                else:
                    logger.warning("Sync skipped: %s", result.get("reason"))
                    database.save_paper_runner_heartbeat(
                        runner_id=RUNNER_ID, status="skipped",
                        last_error=str(result.get("reason", "")),
                        positions="{}", pnl_snapshot=0.0, signals="[]",
                    )
            except Exception as exc:
                logger.error("Sync iteration error: %s", exc, exc_info=True)
                database.save_paper_runner_heartbeat(
                    runner_id=RUNNER_ID, status="error", last_error=str(exc),
                    positions="{}", pnl_snapshot=0.0, signals="[]",
                )

            if _running:
                time.sleep(INTERVAL)

    finally:
        logger.info("IBKR paper sync shutting down — closing adapter")
        adapter.close()
        database.save_paper_runner_heartbeat(
            runner_id=RUNNER_ID, status="stopped", last_error="",
            positions="{}", pnl_snapshot=0.0, signals="[]",
        )
        logger.info("IBKR paper sync stopped cleanly")


if __name__ == "__main__":
    main()
