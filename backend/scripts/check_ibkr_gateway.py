#!/usr/bin/env python3
"""
IBKR paper trading pilot — environment + gateway diagnostic checklist.

Read-only. Each check is independent of the others on purpose (a broken
.env shouldn't hide whether the gateway itself is reachable, and vice versa)
so a single run tells you exactly which layer is broken, not just "IBKR not
configured" — the generic message that turned out to be masking a missing
python-dotenv install during pilot setup.

Usage
─────
  python scripts/check_ibkr_gateway.py            # human-readable checklist
  python scripts/check_ibkr_gateway.py --json      # machine-readable output

Exit code is 1 if any check fails, 0 if all pass — safe to use in a cron
health check without parsing the text output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = os.environ.get("IBKR_RUNNER_DB_PATH", "quant_platform/state/platform.db")


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _check_dotenv_loaded() -> Check:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return Check(".env loaded", False,
                     "python-dotenv is not installed — .env is silently never loaded "
                     "(this exact gap masked IBKR config during initial pilot setup)")
    env_path = ROOT / ".env"
    if not env_path.exists():
        return Check(".env loaded", False, f"{env_path} does not exist")
    before = dict(os.environ)
    load_dotenv(env_path, override=False)
    newly_set = [k for k in os.environ if k not in before]
    # override=False means already-exported vars won't show as "newly set" —
    # that's fine, it means the caller's shell already has them; either way
    # the values ultimately used are readable via os.getenv() below.
    return Check(".env loaded", True,
                 f"{env_path} present and loaded ({len(newly_set)} new var(s) from this process's perspective)")


def _check_env_flag(var: str, expected: str) -> Check:
    val = os.getenv(var, "")
    return Check(f"{var}={expected}", val.strip().lower() == expected.lower(),
                 f"actual value: {val!r}" if val else "not set")


def _check_live_trading_unset() -> Check:
    val = os.getenv("LIVE_TRADING_ENABLED", "")
    passed = val.strip() == ""
    detail = "correctly unset" if passed else f"WARNING: set to {val!r} — live trading must stay disabled"
    return Check("LIVE_TRADING_ENABLED is not set", passed, detail)


def _check_account_id_exists() -> Check:
    val = os.getenv("IBKR_ACCOUNT_ID", "")
    return Check("IBKR account ID exists", bool(val.strip()),
                 "set" if val.strip() else "IBKR_ACCOUNT_ID is empty/unset")


def _check_account_id_prefix() -> Check:
    val = os.getenv("IBKR_ACCOUNT_ID", "")
    passed = val.strip().upper().startswith("DU")
    return Check("Account ID starts with DU (paper)", passed,
                 f"{val[:2]}****** " if val else "no account id to check")


def _check_gateway_and_auth() -> tuple[Check, Check]:
    """Two independent checks from one HTTP round-trip: reachability and
    authentication. Uses the raw IBKRClient (not the adapter), which does
    not call secrets.validate() — so this still runs and reports something
    useful even if the account-id checks above failed."""
    try:
        from quant_platform.execution.brokers.ibkr.secrets import load_secrets
        from quant_platform.execution.brokers.ibkr.client import IBKRClient
    except Exception as exc:
        unreachable = Check("IBKR Gateway reachable", False, f"import failed: {exc}")
        return unreachable, Check("Authenticated session", False, "not checked (import failed)")

    try:
        secrets = load_secrets()
        client = IBKRClient(secrets)
        health = client.health()
    except Exception as exc:
        unreachable = Check("IBKR Gateway reachable", False, str(exc))
        return unreachable, Check("Authenticated session", False, "not checked (client construction failed)")

    reachable = bool(health.get("reachable"))
    authenticated = bool(health.get("authenticated"))
    gateway_url = health.get("gateway_url", secrets.gateway_url)

    reach_check = Check(
        "IBKR Gateway reachable", reachable,
        f"{gateway_url} — {health.get('error') or 'OK'}" if not reachable else gateway_url,
    )
    auth_check = Check(
        "Authenticated session", authenticated,
        "authenticated" if authenticated else (
            "gateway reachable but not authenticated — log in at the gateway's web UI"
            if reachable else "cannot check auth — gateway unreachable"
        ),
    )
    return reach_check, auth_check


def _check_last_sync() -> Check:
    try:
        from quant_platform.core import database
        database.init(DB_PATH)
        snapshot = database.get_latest_ibkr_account_snapshot()
        health_snapshot = database.get_recent_ibkr_gateway_health_snapshots(limit=1)
    except Exception as exc:
        return Check("Last successful IBKR sync", False, f"could not query DB: {exc}")

    if not snapshot:
        return Check("Last successful IBKR sync", False,
                     "no ibkr_account_snapshots row yet — run_sync() has never completed")

    detail = f"last account snapshot at {snapshot.get('snapshot_at')} (equity={snapshot.get('equity')})"
    if health_snapshot:
        h = health_snapshot[0]
        detail += (f"; last gateway health check at {h.get('snapshot_at')} "
                   f"(reachable={bool(h.get('reachable'))}, authenticated={bool(h.get('authenticated'))})")
    # Informational only — presence of a past snapshot doesn't mean "still healthy
    # right now" (that's what the reachability/auth checks above are for), so this
    # always passes if a sync has ever completed.
    return Check("Last successful IBKR sync", True, detail)


def run_all_checks() -> list[Check]:
    checks = [
        _check_dotenv_loaded(),
        _check_env_flag("IBKR_PAPER_TRADING_ENABLED", "true"),
        _check_env_flag("IBKR_PAPER_GATE_MODE", "production"),
        _check_live_trading_unset(),
        _check_account_id_exists(),
        _check_account_id_prefix(),
    ]
    reach, auth = _check_gateway_and_auth()
    checks.append(reach)
    checks.append(auth)
    checks.append(_check_last_sync())
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of a checklist")
    args = parser.parse_args()

    checks = run_all_checks()
    all_passed = all(c.passed for c in checks)

    if args.json:
        print(json.dumps({
            "all_passed": all_passed,
            "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks],
        }, indent=2))
    else:
        print("\n=== IBKR Gateway / Pilot Environment Checklist ===\n")
        width = max(len(c.name) for c in checks) + 2
        for c in checks:
            status = "PASS" if c.passed else "FAIL"
            print(f"[{status}] {c.name:<{width}} {c.detail}")
        print()
        print("ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED — see FAIL rows above")
        print()

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
