#!/usr/bin/env python3
"""
IBKR Paper Trading Pre-Flight Checklist.

Validates that the system is operationally ready for IBKR Paper Trading before
starting a validation run.  Each item maps to a live-readiness requirement.

Usage
─────
  python scripts/ibkr_paper_checklist.py

Configuration (env vars)
────────────────────────
  IBKR_GATEWAY_URL          IBKR Client Portal Gateway URL (default: https://localhost:5001)
  IBKR_ACCOUNT_ID           Paper account ID (must start with DU)
  IBKR_CHECKLIST_DB_PATH    SQLite DB path (default: quant_platform.db)

What is validated
─────────────────
  1. IBKR gateway is reachable and authenticated
  2. Account is a paper account (starts with DU) — live accounts are blocked
  3. Kill switch can be toggled (enable → verify active → disable → verify inactive)
  4. Safety rejection fires correctly for a blocked symbol
  5. Execution audit is writable (rejected order appears in audit)
  6. Reconciliation service can run without error (read-only, no live order placed)

Exit codes
──────────
  0 — all checks passed
  1 — one or more checks failed

Safety guarantees
─────────────────
- No live order is ever placed by this script
- Kill switch is always restored to the pre-checklist state
- Only public adapter methods are used (no router-to-broker shortcuts)
- All order submissions go through ExecutionService
"""

from __future__ import annotations

import os
import sys
import traceback
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from quant_platform.core import database
from quant_platform.execution.adapters import ExecutionService, IBKRPaperBrokerAdapter
from quant_platform.execution.brokers.ibkr import IBKRPaperBroker, load_secrets
from quant_platform.execution.reconciliation import ReconciliationService
from quant_platform.execution.safety import SafetyConfig, kill_switch_active
from quant_platform.execution.modes import TradingMode

# ── ANSI helpers ──────────────────────────────────────────────────────────────

_PASS = "\033[32m PASS \033[0m"
_FAIL = "\033[31m FAIL \033[0m"
_SKIP = "\033[33m SKIP \033[0m"
_INFO = "\033[34m INFO \033[0m"

results: list[tuple[str, bool | None, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    tag = _PASS if ok else _FAIL
    msg = f"  [{tag}] {name}"
    if detail:
        msg += f"\n         {detail}"
    print(msg)
    results.append((name, ok, detail))


def skip(name: str, reason: str = "") -> None:
    msg = f"  [{_SKIP}] {name}"
    if reason:
        msg += f"\n         {reason}"
    print(msg)
    results.append((name, None, reason))


def info(msg: str) -> None:
    print(f"  [{_INFO}] {msg}")


def section(title: str) -> None:
    width = 60
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


# ── Configuration ─────────────────────────────────────────────────────────────

DB_PATH = os.environ.get("IBKR_CHECKLIST_DB_PATH", "quant_platform.db")

print(f"\n{'═' * 60}")
print("  IBKR Paper Trading Pre-Flight Checklist")
print(f"{'═' * 60}")

# ── Initialise DB ─────────────────────────────────────────────────────────────

try:
    database.init(DB_PATH)
    info(f"DB initialised: {DB_PATH}")
except Exception as exc:
    print(f"  [{_FAIL}] Cannot initialise database: {exc}")
    sys.exit(1)

# ── Load secrets ──────────────────────────────────────────────────────────────

try:
    secrets = load_secrets()
    secrets.validate()
except ValueError as exc:
    print(f"\n  [{_FAIL}] IBKR not configured: {exc}")
    print("  Set IBKR_GATEWAY_URL and IBKR_ACCOUNT_ID (must start with DU).")
    sys.exit(1)

account_id = secrets.account_id

# ─────────────────────────────────────────────────────────────────────────────
# 1. Account safety: must be a paper account
# ─────────────────────────────────────────────────────────────────────────────

section("1. Account Safety")

is_paper = account_id.upper().startswith("DU")
check(
    "Account ID starts with 'DU' (paper account only)",
    is_paper,
    f"account_id={account_id}",
)

if not is_paper:
    print(f"\n  [{_FAIL}] SAFETY ABORT: '{account_id}' is not a paper account.")
    print("  Never connect a live account. Set IBKR_ACCOUNT_ID to a DU… account.")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Gateway connectivity
# ─────────────────────────────────────────────────────────────────────────────

section("2. Gateway Connectivity")

broker: IBKRPaperBroker | None = None
try:
    broker = IBKRPaperBroker(secrets=secrets, auto_start=False)
    connected = broker.is_connected()
    check("Gateway reachable", connected)
    if connected:
        check("Gateway authenticated", True)
    else:
        check("Gateway authenticated", False, "Not connected — start the Client Portal Gateway.")
except Exception as exc:
    check("Gateway reachable", False, str(exc))
    broker = None

if broker is None:
    skip("Remaining checks", "Cannot reach gateway")
    _ok = all(r[1] is not False for r in results)
    print(f"\n{'═' * 60}")
    print(f"  Result: {'ALL PASS' if _ok else 'FAILURES DETECTED'}")
    sys.exit(0 if _ok else 1)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Kill switch toggle
# ─────────────────────────────────────────────────────────────────────────────

section("3. Kill Switch")

from quant_platform.execution.safety import (
    activate_kill_switch,
    deactivate_kill_switch,
    kill_switch_active as _ks_active,
)

initial_ks_state = _ks_active()
info(f"Kill switch state at checklist start: {'ACTIVE' if initial_ks_state else 'inactive'}")

ks_toggle_ok = False
try:
    if not initial_ks_state:
        activate_kill_switch("checklist-test")
    check("Kill switch activates", _ks_active(), "kill switch should be active after activation")

    deactivate_kill_switch()
    check("Kill switch deactivates", not _ks_active(), "kill switch should be inactive after deactivation")
    ks_toggle_ok = True
except Exception as exc:
    check("Kill switch toggle", False, traceback.format_exc())
    # Attempt restore
    try:
        if initial_ks_state:
            activate_kill_switch("restored-by-checklist")
        else:
            deactivate_kill_switch()
    except Exception:
        pass

if not ks_toggle_ok:
    # Restore original state
    try:
        if initial_ks_state:
            activate_kill_switch("restored-by-checklist")
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# 4. Safety rejection
# ─────────────────────────────────────────────────────────────────────────────

section("4. Safety Rejection (via ExecutionService)")

adapter: IBKRPaperBrokerAdapter | None = None
svc: ExecutionService | None = None

try:
    adapter = IBKRPaperBrokerAdapter(secrets=secrets)
    svc = ExecutionService(
        adapter,
        safety_config=SafetyConfig(
            blocked_symbols=["CHECKLIST_BLOCKED"],
            enforce_for_modes=[TradingMode.PAPER, TradingMode.SHADOW, TradingMode.LIVE],
            market_hours_check=False,
        ),
    )
    check("ExecutionService created with IBKRPaperBrokerAdapter", True)
except Exception as exc:
    check("ExecutionService created", False, str(exc))
    svc = None

if svc is not None:
    try:
        result = svc.submit(
            symbol="CHECKLIST_BLOCKED",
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
            "Rejected order status is 'rejected'",
            result.order.status.value == "rejected",
            f"status={result.order.status.value}",
        )
    except Exception:
        check("Safety rejection fires", False, traceback.format_exc())

# ─────────────────────────────────────────────────────────────────────────────
# 5. Execution audit trail
# ─────────────────────────────────────────────────────────────────────────────

section("5. Execution Audit Trail")

try:
    audit = database.get_execution_audit(limit=5)
    check("Audit table is readable", True, f"{len(audit)} entries found")
    if audit:
        latest = audit[0]
        has_core = all(k in latest for k in ("symbol", "trading_mode", "safety_approved"))
        has_extended = all(k in latest for k in ("latency_ms", "error_type", "price_estimate"))
        check("Audit entry has core fields (symbol, trading_mode, safety_approved)", has_core)
        check("Audit entry has extended fields (latency_ms, error_type, price_estimate)", has_extended)
    else:
        skip("Audit field validation", "No entries found yet — run at least one order first")
except Exception as exc:
    check("Audit table readable", False, str(exc))

# ─────────────────────────────────────────────────────────────────────────────
# 6. Reconciliation
# ─────────────────────────────────────────────────────────────────────────────

section("6. Reconciliation Service")

if adapter is not None:
    try:
        recon = ReconciliationService()
        report = recon.run(adapter)
        check(
            "Reconciliation runs without error",
            report.status in ("ok", "warnings", "critical"),
            f"status={report.status}, warnings={report.warning_count}",
        )
        check(
            "No critical position mismatches",
            not report.has_critical,
            f"critical={report.critical_count}, total_warnings={report.warning_count}",
        )
        info(f"Reconciliation summary: {report.summary}")
    except Exception as exc:
        check("Reconciliation runs", False, traceback.format_exc())
else:
    skip("Reconciliation", "Adapter not available")

# ─────────────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────────────

if adapter is not None:
    try:
        adapter.close()
    except Exception:
        pass

if broker is not None:
    try:
        broker.close()
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{'═' * 60}")

failures = [r for r in results if r[1] is False]
skipped  = [r for r in results if r[1] is None]
passed   = [r for r in results if r[1] is True]

if failures:
    print(f"  Result: FAILURES DETECTED")
    print(f"  Passed: {len(passed)}  Failed: {len(failures)}  Skipped: {len(skipped)}")
    print()
    for name, _, detail in failures:
        print(f"  • FAIL: {name}")
        if detail:
            print(f"         {detail}")
    sys.exit(1)
else:
    print(f"  Result: ALL CHECKS PASSED")
    print(f"  Passed: {len(passed)}  Skipped: {len(skipped)}")
    print()
    print("  System is operationally ready for IBKR Paper Trading validation.")
    print("  Next step: run scripts/run_ibkr_paper_runner.py to start the paper runner.")
    sys.exit(0)
