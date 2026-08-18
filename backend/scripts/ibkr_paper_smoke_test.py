#!/usr/bin/env python3
"""
IBKR Paper Account Smoke Test.

Validates end-to-end connectivity and safety plumbing for the IBKR paper
trading integration.  ALL order placement goes through ExecutionService —
never directly to the broker.

Usage
─────
# Read-only (connectivity + safety checks only — no order placed):
python scripts/ibkr_paper_smoke_test.py

# With optional test order (requires explicit opt-in env var):
IBKR_ALLOW_TEST_ORDER=true python scripts/ibkr_paper_smoke_test.py

Configuration (env vars)
────────────────────────
  IBKR_GATEWAY_URL              IBKR Client Portal Gateway URL
                                    default: https://localhost:5001
  IBKR_ACCOUNT_ID               Your paper account ID (must start with DU)
  IBKR_EXPECTED_ACCOUNT_ID      If set, smoke test aborts when account doesn't match
  IBKR_EXPECTED_ACCOUNT_PREFIX  Required account prefix (default: DU)
  IBKR_SMOKE_TEST_SYMBOL        Symbol used for price checks + test order (default: AAPL)
  IBKR_ALLOW_TEST_ORDER         Set to 'true' to place a real 1-share test order

Safety guarantees
─────────────────
- Smoke test never bypasses ExecutionService
- Test order is rejected first by a blocked-symbol check (safety rejection test)
- Live order is only placed if IBKR_ALLOW_TEST_ORDER=true AND the symbol passes
  all safety guardrails
- Account must match IBKR_EXPECTED_ACCOUNT_PREFIX — live accounts are blocked
- Kill switch check is verified
"""

from __future__ import annotations

import os
import sys
import traceback
import tempfile
from pathlib import Path

# Allow running from repository root without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from quant_platform.execution.adapters import ExecutionService, IBKRPaperBrokerAdapter
from quant_platform.execution.brokers.ibkr import IBKRPaperBroker, load_secrets
from quant_platform.execution.safety import SafetyConfig, kill_switch_active
from quant_platform.execution.modes import TradingMode
from quant_platform.core import database

# ── Configuration from env vars ───────────────────────────────────────────────

EXPECTED_ACCOUNT_ID     = os.environ.get("IBKR_EXPECTED_ACCOUNT_ID", "")
EXPECTED_ACCOUNT_PREFIX = os.environ.get("IBKR_EXPECTED_ACCOUNT_PREFIX", "DU").upper()
SMOKE_TEST_SYMBOL       = os.environ.get("IBKR_SMOKE_TEST_SYMBOL", "AAPL").upper()
ALLOW_TEST_ORDER        = os.environ.get("IBKR_ALLOW_TEST_ORDER", "").lower() == "true"

# ── Helpers ───────────────────────────────────────────────────────────────────

_PASS = "\033[32mPASS\033[0m"
_FAIL = "\033[31mFAIL\033[0m"
_SKIP = "\033[33mSKIP\033[0m"

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    tag = _PASS if ok else _FAIL
    msg = f"  [{tag}] {name}"
    if detail:
        msg += f"\n         {detail}"
    print(msg)
    results.append((name, ok, detail))


def section(title: str) -> None:
    print(f"\n── {title} {'─' * max(0, 50 - len(title))}")


# ── Initialise DB (temp file for smoke test) ──────────────────────────────────

_tmp_db = tempfile.mktemp(suffix=".db")
database.init(_tmp_db)

# ── Load secrets ──────────────────────────────────────────────────────────────

secrets = load_secrets()
try:
    secrets.validate()
except ValueError as exc:
    print(f"\n[{_FAIL}] IBKR not configured: {exc}")
    print(f"  Set IBKR_GATEWAY_URL and IBKR_ACCOUNT_ID (must start with {EXPECTED_ACCOUNT_PREFIX})")
    sys.exit(1)

# ── 1. Account safety pre-check ───────────────────────────────────────────────

section("Account Safety Pre-checks")

account_id = secrets.account_id
has_required_prefix = account_id.upper().startswith(EXPECTED_ACCOUNT_PREFIX)

check(
    f"Account ID starts with '{EXPECTED_ACCOUNT_PREFIX}' (paper account prefix)",
    has_required_prefix,
    f"account_id={account_id}, required_prefix={EXPECTED_ACCOUNT_PREFIX}",
)

if not has_required_prefix:
    print(f"\n[{_FAIL}] ACCOUNT SAFETY: '{account_id}' does not start with '{EXPECTED_ACCOUNT_PREFIX}'. "
          f"Set IBKR_EXPECTED_ACCOUNT_PREFIX or use a valid paper account.")
    sys.exit(1)

if EXPECTED_ACCOUNT_ID:
    check(
        f"Account matches expected IBKR_EXPECTED_ACCOUNT_ID",
        account_id == EXPECTED_ACCOUNT_ID,
        f"found={account_id}, expected={EXPECTED_ACCOUNT_ID}",
    )
    if account_id != EXPECTED_ACCOUNT_ID:
        print(f"\n[{_FAIL}] Account mismatch: got '{account_id}', expected '{EXPECTED_ACCOUNT_ID}'. "
              f"Aborting to prevent wrong-account operations.")
        sys.exit(1)
else:
    print(f"  [INFO] IBKR_EXPECTED_ACCOUNT_ID not set — skipping exact account match "
          f"(account={account_id})")

check(
    "Kill switch is inactive at startup",
    not kill_switch_active(),
    "kill switch must be off before smoke test",
)

# ── 2. Gateway connectivity ───────────────────────────────────────────────────

section("Gateway Connectivity")

try:
    broker = IBKRPaperBroker(secrets=secrets, auto_start=False)
    connected = broker.is_connected()
    check("Gateway reachable and authenticated", connected)
except Exception as exc:
    check("Gateway reachable and authenticated", False, str(exc))
    print(f"\n  Cannot reach gateway — skipping remaining tests.")
    broker = None

if broker is None:
    _ok = all(r[1] for r in results)
    print(f"\n{'═' * 52}")
    print(f"  Result: {'ALL PASS' if _ok else 'FAILURES DETECTED'}")
    sys.exit(0 if _ok else 1)

# ── 3. Account info ───────────────────────────────────────────────────────────

section("Account Information")

try:
    account = broker.get_account()
    check("Account equity > 0", account.equity > 0, f"equity={account.equity:,.2f}")
    check("Account broker tag is 'ibkr_paper'", account.broker == "ibkr_paper")
    check("Account currency is USD", account.currency == "USD")
except Exception as exc:
    check("Account summary retrieved", False, str(exc))

# ── 4. Positions ──────────────────────────────────────────────────────────────

section("Positions")

try:
    positions = broker.get_all_positions()
    check("Positions endpoint returns a list", isinstance(positions, list))
    for p in positions[:3]:
        check(f"  Position {p.symbol} has non-zero quantity", p.quantity != 0)
except Exception as exc:
    check("Positions retrieved", False, str(exc))

# ── 5. Open orders ────────────────────────────────────────────────────────────

section("Open Orders")

try:
    orders = broker.get_open_orders()
    check("Orders endpoint returns a list", isinstance(orders, list))
except Exception as exc:
    check("Orders retrieved", False, str(exc))

# ── 6. Market data ────────────────────────────────────────────────────────────

section("Market Data")

for sym in (SMOKE_TEST_SYMBOL, "SPY"):
    try:
        price = broker.get_latest_price(sym)
        check(f"Price for {sym} is available", price is not None and price > 0,
              f"price={price}")
    except Exception as exc:
        check(f"Price for {sym}", False, str(exc))

broker.close()

# ── 7. ExecutionService — adapter setup ───────────────────────────────────────

section("ExecutionService Setup (public adapter API only)")

try:
    adapter = IBKRPaperBrokerAdapter(secrets=secrets)
    svc = ExecutionService(
        adapter,
        safety_config=SafetyConfig(
            blocked_symbols=["SMOKE_BLOCKED"],
            enforce_for_modes=[TradingMode.PAPER, TradingMode.SHADOW, TradingMode.LIVE],
            market_hours_check=False,  # smoke test can run outside market hours
        ),
    )
    check("ExecutionService created with IBKRPaperBrokerAdapter", True)
    check("adapter.account_id is accessible via public property",
          isinstance(adapter.account_id, str),
          f"account_id={adapter.account_id}")
    check(
        f"adapter.account_id starts with '{EXPECTED_ACCOUNT_PREFIX}'",
        adapter.account_id.upper().startswith(EXPECTED_ACCOUNT_PREFIX),
        f"adapter.account_id={adapter.account_id}",
    )
    # Verify price lookup uses the public adapter method (not _ibkr internals)
    price_via_adapter = adapter.get_latest_price(SMOKE_TEST_SYMBOL)
    check(
        f"adapter.get_latest_price('{SMOKE_TEST_SYMBOL}') accessible via public method",
        price_via_adapter is None or price_via_adapter > 0,
        f"price={price_via_adapter}",
    )
except Exception as exc:
    check("ExecutionService created", False, str(exc))
    svc = None

# ── 8. Safety rejection with blocked symbol ───────────────────────────────────

section("Safety Enforcement")

if svc is not None:
    try:
        result = svc.submit(
            symbol="SMOKE_BLOCKED",
            side="buy",
            quantity=1,
            price=100.0,
        )
        check(
            "Blocked symbol rejected by safety guardrails",
            not result.safety.approved,
            f"rejection_reason={result.safety.rejection_reason}",
        )
        check(
            "Rejected order status is REJECTED",
            result.order.status.value == "rejected",
        )
    except Exception:
        check("Safety rejection test", False, traceback.format_exc())
else:
    check("Safety rejection test", False, "ExecutionService not available")

# ── 9. Optional test order ────────────────────────────────────────────────────

section("Optional Test Order")

if not ALLOW_TEST_ORDER:
    print(f"  [{_SKIP}] Live order skipped (set IBKR_ALLOW_TEST_ORDER=true to enable)")
    results.append(("Live order (opt-in)", True, "skipped by default"))
elif svc is not None:
    try:
        # Buy 1 share at market — smallest possible test order
        result = svc.submit(
            symbol=SMOKE_TEST_SYMBOL,
            side="buy",
            quantity=1,
            price=0.0,   # market order
        )
        if result.safety.approved:
            check(
                f"Test order submitted through ExecutionService ({SMOKE_TEST_SYMBOL})",
                result.order.status.value in ("pending", "filled", "partial"),
                f"status={result.order.status.value}, order_id={result.order.order_id}",
            )
        else:
            check(
                "Test order safety check",
                False,
                f"safety rejected: {result.safety.rejection_reason}",
            )
    except Exception:
        check("Test order", False, traceback.format_exc())

# ── 10. Execution audit trail ─────────────────────────────────────────────────

section("Execution Audit Trail")

try:
    audit = database.get_execution_audit(limit=10)
    check("Execution audit has entries", len(audit) > 0,
          f"{len(audit)} entries found")
    if audit:
        latest = audit[0]
        check("Audit entry has core fields",
              all(k in latest for k in ("symbol", "trading_mode", "broker_adapter",
                                        "safety_approved")))
        check("Audit entry has extended fields (latency_ms, error_type)",
              all(k in latest for k in ("latency_ms", "error_type", "price_estimate")))
except Exception as exc:
    check("Execution audit readable", False, str(exc))

# ── Summary ───────────────────────────────────────────────────────────────────

if svc is not None:
    adapter.close()

print(f"\n{'═' * 52}")
failures = [r for r in results if not r[1]]
if failures:
    print(f"  Result: FAILURES DETECTED ({len(failures)}/{len(results)} failed)")
    for name, _, detail in failures:
        print(f"    • {name}: {detail}")
    sys.exit(1)
else:
    print(f"  Result: ALL PASS ({len(results)}/{len(results)})")
    sys.exit(0)

# Clean up temp DB
try:
    import os as _os
    _os.unlink(_tmp_db)
except Exception:
    pass
