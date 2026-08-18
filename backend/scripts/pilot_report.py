#!/usr/bin/env python3
"""
30-day IBKR paper trading pilot — reporting only.

Read-only. Never mutates strategy status, never changes thresholds, never
touches the scheduler or the kill switch. Every metric is pulled from data
the autonomous pipeline already produces (evaluate_performance_gate(),
profitability_validations, strategy_lifecycles, readiness_reports) — this
script does not compute anything the pipeline doesn't already compute for
its own gating decisions; it just aggregates and presents it.

Usage
─────
  python scripts/pilot_report.py                  # daily summary
  python scripts/pilot_report.py --decision-report # full 7-question end-of-pilot report
  python scripts/pilot_report.py --json            # machine-readable output

Trading-day count is derived from autonomous_jobs rows with
status='completed' and dry_run=0, on or after the pilot's started_at
(read from quant_platform/state/paper_trading_pilot.json) — not a manual
counter, so it can't drift from what the scheduler actually ran.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = os.environ.get("IBKR_RUNNER_DB_PATH", "quant_platform/state/platform.db")
PILOT_MARKER_PATH = ROOT / "quant_platform" / "state" / "paper_trading_pilot.json"

from quant_platform.core import database  # noqa: E402
from quant_platform.core.timeutils import now_syd_iso, parse_syd  # noqa: E402
from quant_platform.execution import ibkr_paper_pipeline as pipe  # noqa: E402
from quant_platform.strategy_discovery.definitions import StrategyStatus  # noqa: E402

# Statuses a strategy must have reached at least once to be "in the pilot" —
# i.e. it got past shadow trading onto the IBKR paper account.
_IN_SCOPE_STATUSES = (
    StrategyStatus.IB_PAPER_ELIGIBLE.value,
    StrategyStatus.IB_PAPER_ACTIVE.value,
    StrategyStatus.IB_PAPER_DEGRADED.value,
    StrategyStatus.IB_PAPER_PAUSED.value,
    StrategyStatus.LIVE_READY.value,
)


def _load_pilot_marker() -> dict:
    if not PILOT_MARKER_PATH.exists():
        print(f"No pilot marker at {PILOT_MARKER_PATH} — has the pilot been started?", file=sys.stderr)
        sys.exit(1)
    return json.loads(PILOT_MARKER_PATH.read_text())


def _trading_days_elapsed(started_at: str) -> int:
    jobs = database.get_autonomous_jobs(limit=1000)
    count = 0
    for j in jobs:
        if j.get("status") != "completed" or int(j.get("dry_run") or 0) != 0:
            continue
        try:
            if parse_syd(j["started_at"]) >= parse_syd(started_at):
                count += 1
        except (ValueError, KeyError):
            continue
    return count


def _in_scope_candidates() -> list[dict]:
    seen: dict[str, dict] = {}
    for status in _IN_SCOPE_STATUSES:
        for c in database.get_strategy_candidates(status=status, limit=500, exclude_dry_run=True):
            seen[c["id"]] = c
    return list(seen.values())


# ── Lifecycle diagnostics ──────────────────────────────────────────────────────
# Answers "why is nothing showing up in IBKR paper trading yet" by showing the
# whole funnel, not just the tail end of it — is the pilot on Day 0 (expected
# empty), are strategies stuck earlier in the pipeline, or has something been
# rejected/degraded along the way. Bucketing mirrors the same precedence used
# by src/app/registry/page.tsx's candidateDisplayStage() (repository root) for
# consistency across the whole system, split further into IBKR_ELIGIBLE vs
# IBKR_ACTIVE since that distinction is exactly what's being diagnosed here.

_LIFECYCLE_BUCKET_ORDER = [
    "retired", "degraded", "paused", "rejected", "live_ready",
    "ibkr_paper_active", "ibkr_paper_eligible", "shadow", "paper", "candidate",
]


def _lifecycle_bucket(status: str | None, lifecycle_status: str | None) -> str:
    if lifecycle_status in ("retired", "archived"):
        return "retired"
    if status == "IB_PAPER_DEGRADED" or lifecycle_status == "degraded":
        return "degraded"
    if status == "IB_PAPER_PAUSED" or lifecycle_status == "paused":
        return "paused"
    if status == "FAILED_FILTER":
        return "rejected"
    if status == "LIVE_READY":
        return "live_ready"
    if status == "IB_PAPER_ACTIVE":
        return "ibkr_paper_active"
    if status == "IB_PAPER_ELIGIBLE":
        return "ibkr_paper_eligible"
    if lifecycle_status == "shadow":
        return "shadow"
    if status in ("PAPER_TRADING", "PAPER_TRADING_CANDIDATE") or lifecycle_status in ("paper", "validating"):
        return "paper"
    return "candidate"


def _compute_lifecycle_diagnostics() -> dict[str, int]:
    """Lightweight status+lifecycle-status pull — deliberately not
    get_strategy_candidates() (SELECT * on a table with large JSON blob
    columns like equity_curve), since this only needs two fields per row
    across potentially thousands of candidates."""
    conn = sqlite3.connect(database._DB_PATH)
    rows = conn.execute(
        """SELECT sc.status, sl.status AS lifecycle_status
           FROM strategy_candidates sc
           LEFT JOIN strategy_lifecycles sl ON sl.strategy_id = sc.id
           WHERE sc.dry_run = 0"""
    ).fetchall()
    conn.close()

    counts = {bucket: 0 for bucket in _LIFECYCLE_BUCKET_ORDER}
    for status, lifecycle_status in rows:
        counts[_lifecycle_bucket(status, lifecycle_status)] += 1
    return counts


def _print_lifecycle_diagnostics(counts: dict[str, int]) -> None:
    labels = {
        "candidate": "Candidate",
        "paper": "Paper",
        "shadow": "Shadow",
        "ibkr_paper_eligible": "IBKR_PAPER_ELIGIBLE",
        "ibkr_paper_active": "IBKR_PAPER_ACTIVE",
        "live_ready": "Live Ready",
        "rejected": "Rejected",
        "degraded": "Degraded",
        "paused": "Paused",
        "retired": "Retired",
    }
    total = sum(counts.values())
    print("=== Lifecycle Diagnostics (where is everything right now) ===\n")
    for bucket in _LIFECYCLE_BUCKET_ORDER:
        label = labels.get(bucket, bucket)
        print(f"  {label:<22} {counts[bucket]:>5}")
    print(f"  {'Total candidates':<22} {total:>5}\n")

    if counts["ibkr_paper_eligible"] == 0 and counts["ibkr_paper_active"] == 0:
        if counts["shadow"] == 0:
            reason = (
                "Nothing has reached IBKR paper trading because nothing has reached "
                "'shadow' lifecycle yet — check the Candidate/Paper counts above; "
                "strategies are still earlier in the pipeline (expected on early days)."
            )
        else:
            reason = (
                f"{counts['shadow']} strategy(ies) are in shadow but none have passed "
                "ibkr_paper_eligibility_check yet — check min_shadow_days/min_shadow_sharpe "
                "thresholds in ibkr_paper_pipeline.DEFAULT_IBKR_ELIGIBILITY_THRESHOLDS, or "
                "whether a symbol conflict is blocking them (see check_eligibility() reasons)."
            )
        print(f"  -> {reason}\n")


def _strategy_snapshot(candidate: dict) -> dict:
    cid = candidate["id"]
    qualifies, reasons, gate_metrics = pipe.evaluate_performance_gate(cid)

    profitability = database.get_latest_profitability_validation(cid)
    after_cost = {}
    if profitability:
        raw = profitability.get("after_cost_metrics")
        after_cost = json.loads(raw) if isinstance(raw, str) else (raw or {})

    lifecycle = database.get_lifecycle(cid) or {}
    transitions = database.get_recent_transitions(strategy_id=cid, limit=50)
    ever_degraded = any(t.get("to_status") in ("degraded", "watchlist", "paused") for t in transitions)

    readiness_reports = database.get_readiness_reports(cid, limit=1)
    live_ready = bool(readiness_reports and readiness_reports[0].get("approved_for_live"))

    net_pnl_after_costs = after_cost.get("net_pnl_after_costs")
    after_cost_sharpe = after_cost.get("after_cost_sharpe")

    return {
        "id": cid,
        "name": candidate.get("name"),
        "status": candidate.get("status"),
        "lifecycle_status": lifecycle.get("status"),
        "ever_degraded": ever_degraded,
        "ibkr_paper_days": gate_metrics.get("ibkr_paper_days"),
        "ibkr_paper_trades": gate_metrics.get("ibkr_paper_trades"),
        "net_pnl_arrival_price": gate_metrics.get("ibkr_paper_net_pnl"),
        "net_pnl_after_costs": net_pnl_after_costs,
        "after_cost_sharpe": after_cost_sharpe,
        "avg_clv": gate_metrics.get("ibkr_paper_avg_clv"),
        "max_drawdown": gate_metrics.get("ibkr_paper_max_drawdown"),
        "reconciliation_clean_days": gate_metrics.get("ibkr_reconciliation_clean_days"),
        "order_error_count": gate_metrics.get("ibkr_order_error_count"),
        "gate_qualifies": qualifies,
        "gate_fail_reasons": reasons,
        "live_ready": live_ready,
        "profitability_passed": bool(profitability and profitability.get("passed")),
    }


def _print_daily_summary(snapshots: list[dict], trading_days: int, target_days: int) -> None:
    print(f"\n=== IBKR Paper Trading Pilot — Day {trading_days}/{target_days} ===\n")
    if not snapshots:
        print("No strategies have reached IBKR paper trading yet.")
        return

    header = (
        f"{'Strategy':<28} {'Status':<18} {'Lifecycle':<10} {'Days':>5} {'Trades':>7} "
        f"{'AfterCostPnL':>13} {'CLV':>8} {'MaxDD':>7} {'Recon':>8} {'Errs':>5} {'Gate':>6}"
    )
    print(header)
    print("-" * len(header))
    for s in snapshots:
        name = (s["name"] or s["id"])[:27]
        after_cost_pnl = "n/a" if s["net_pnl_after_costs"] is None else f"{s['net_pnl_after_costs']:.2f}"
        clv = "n/a" if s["avg_clv"] is None else f"{s['avg_clv']:.2%}"
        max_dd = "n/a" if s["max_drawdown"] is None else f"{s['max_drawdown']:.1%}"
        recon = f"{s['reconciliation_clean_days']}d"
        print(
            f"{name:<28} {s['status']:<18} {str(s['lifecycle_status']):<10} "
            f"{str(s['ibkr_paper_days']):>5} {str(s['ibkr_paper_trades']):>7} "
            f"{after_cost_pnl:>13} {clv:>8} {max_dd:>7} {recon:>8} "
            f"{s['order_error_count']:>5} {'PASS' if s['gate_qualifies'] else 'FAIL':>6}"
        )
    print()


def _print_decision_report(snapshots: list[dict], trading_days: int) -> None:
    print(f"\n=== 30-Day Pilot Decision Report — {trading_days} trading days completed ===\n")

    def _section(title: str, items: list[str]) -> None:
        print(f"{title} ({len(items)})")
        if not items:
            print("  none")
        for name in items:
            print(f"  - {name}")
        print()

    def _name(s: dict) -> str:
        return f"{s['name'] or s['id']} [{s['id'][:8]}]"

    survived = [s for s in snapshots if s["lifecycle_status"] not in ("retired", "archived")]
    degraded = [s for s in snapshots if s["ever_degraded"]]
    positive_after_cost = [
        s for s in snapshots
        if s["net_pnl_after_costs"] is not None and s["net_pnl_after_costs"] > 0
    ]
    positive_clv = [s for s in snapshots if s["avg_clv"] is not None and s["avg_clv"] > 0]
    clean_reconciliation = [s for s in snapshots if s["order_error_count"] == 0]
    live_candidates = [s for s in snapshots if s["gate_qualifies"] and s["live_ready"]]
    should_retire = [
        s for s in snapshots
        if s["lifecycle_status"] in ("degraded", "paused")
        or (s["net_pnl_after_costs"] is not None and s["net_pnl_after_costs"] < 0 and s["ibkr_paper_trades"] and s["ibkr_paper_trades"] >= 10)
    ]

    _section("1. Survived (not retired/archived)", [_name(s) for s in survived])
    _section("2. Degraded at any point", [_name(s) for s in degraded])
    _section("3. Positive after-cost PnL", [_name(s) for s in positive_after_cost])
    _section("4. Positive CLV (execution quality vs. arrival price)", [_name(s) for s in positive_clv])
    _section("5. Clean reconciliation (zero order errors)", [_name(s) for s in clean_reconciliation])
    _section("6. Live-readiness candidates (gate passes + live-ready approved)", [_name(s) for s in live_candidates])
    _section("7. Should be retired", [_name(s) for s in should_retire])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-report", action="store_true",
                         help="Print the full 7-question end-of-pilot decision report")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of a table")
    args = parser.parse_args()

    database.init(DB_PATH)
    marker = _load_pilot_marker()
    trading_days = _trading_days_elapsed(marker["started_at"])
    target_days = marker["target_trading_days"]

    candidates = _in_scope_candidates()
    snapshots = [_strategy_snapshot(c) for c in candidates]
    lifecycle_counts = _compute_lifecycle_diagnostics()

    if args.json:
        print(json.dumps({
            "trading_days_elapsed": trading_days,
            "target_trading_days": target_days,
            "generated_at": now_syd_iso(),
            "lifecycle_diagnostics": lifecycle_counts,
            "strategies": snapshots,
        }, indent=2, default=str))
        return

    _print_daily_summary(snapshots, trading_days, target_days)
    _print_lifecycle_diagnostics(lifecycle_counts)

    if args.decision_report or trading_days >= target_days:
        if trading_days < target_days:
            print(f"(Only {trading_days}/{target_days} trading days elapsed — "
                  f"decision report requested early with --decision-report.)\n")
        _print_decision_report(snapshots, trading_days)


if __name__ == "__main__":
    main()
