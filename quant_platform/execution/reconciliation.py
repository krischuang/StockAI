"""
IBKR Paper PnL Reconciliation Service.

Compares internal system state (execution audit) against the live IBKR paper
account state.  Any mismatch is recorded as a warning or critical alert and
blocks live-readiness promotion until resolved.

Checks performed
────────────────
  1. Position quantities — net fills in execution_audit vs IBKR-reported positions
  2. Equity sanity     — IBKR equity must be positive
  3. Gateway reachability — critical if IBKR cannot be reached

Usage
─────
  from quant_platform.execution.reconciliation import ReconciliationService
  from quant_platform.execution.adapters import IBKRPaperBrokerAdapter

  svc = ReconciliationService()
  report = svc.run(adapter)
  print(report.status, report.critical_count)
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from ..core import database

logger = logging.getLogger(__name__)


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ReconciliationWarning:
    warning_type: str
    severity: str           # "warning" | "critical"
    symbol: str
    system_value: str
    ibkr_value: str
    details: str


@dataclass
class ReconciliationReport:
    run_id: str
    account_id: str
    run_at: str
    status: str             # "ok" | "warnings" | "critical"
    matched_count: int
    warnings: list[ReconciliationWarning]
    ibkr_equity: float
    ibkr_cash: float
    summary: str

    @property
    def has_critical(self) -> bool:
        return any(w.severity == "critical" for w in self.warnings)

    @property
    def warning_count(self) -> int:
        return sum(1 for w in self.warnings if w.severity == "warning")

    @property
    def critical_count(self) -> int:
        return sum(1 for w in self.warnings if w.severity == "critical")

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "account_id": self.account_id,
            "run_at": self.run_at,
            "status": self.status,
            "matched_count": self.matched_count,
            "warning_count": self.warning_count,
            "critical_count": self.critical_count,
            "ibkr_equity": self.ibkr_equity,
            "ibkr_cash": self.ibkr_cash,
            "summary": self.summary,
            "warnings": [
                {
                    "warning_type": w.warning_type,
                    "severity": w.severity,
                    "symbol": w.symbol,
                    "system_value": w.system_value,
                    "ibkr_value": w.ibkr_value,
                    "details": w.details,
                }
                for w in self.warnings
            ],
        }


# ── Service ───────────────────────────────────────────────────────────────────

class ReconciliationService:
    """Compares IBKR gateway state against our execution audit."""

    def run(self, adapter) -> ReconciliationReport:
        """
        Run a full reconciliation pass.

        Parameters
        ──────────
        adapter : IBKRPaperBrokerAdapter (or any adapter with get_all_positions,
                  get_account, get_open_orders, account_id)

        Returns
        ───────
        ReconciliationReport — persisted to DB before returning.
        """
        run_id = str(uuid.uuid4())
        run_at = datetime.utcnow().isoformat()
        account_id = getattr(adapter, "account_id", "")
        warnings: list[ReconciliationWarning] = []

        # ── 1. Fetch IBKR state ───────────────────────────────────────────────
        try:
            ibkr_positions_list = adapter.get_all_positions()
            ibkr_account = adapter.get_account()
        except Exception as exc:
            logger.error("Reconciliation: IBKR gateway unreachable: %s", exc)
            warnings.append(ReconciliationWarning(
                warning_type="ibkr_unreachable", severity="critical",
                symbol="", system_value="", ibkr_value="",
                details=f"Cannot reach IBKR gateway: {exc}",
            ))
            report = ReconciliationReport(
                run_id=run_id, account_id=account_id, run_at=run_at,
                status="critical", matched_count=0, warnings=warnings,
                ibkr_equity=0.0, ibkr_cash=0.0,
                summary="IBKR gateway unreachable",
            )
            self._persist(report)
            return report

        ibkr_qty: dict[str, float] = {
            p.symbol: float(p.quantity) for p in ibkr_positions_list
        }

        # ── 2. Compute system net positions from execution audit ───────────────
        try:
            audit = database.get_execution_audit(limit=10_000)
        except Exception as exc:
            logger.warning("Reconciliation: cannot read execution_audit: %s", exc)
            audit = []

        system_net_qty: dict[str, float] = {}
        for r in audit:
            if r.get("submitted_to_broker") and r.get("broker_order_id"):
                sym = r["symbol"]
                qty = float(r["quantity"]) * (1.0 if r["side"] == "buy" else -1.0)
                system_net_qty[sym] = system_net_qty.get(sym, 0.0) + qty

        # ── 3. Compare positions ──────────────────────────────────────────────
        all_symbols = set(system_net_qty.keys()) | set(ibkr_qty.keys())
        matched = 0
        for sym in sorted(all_symbols):
            sys_q = round(system_net_qty.get(sym, 0.0), 4)
            ibkr_q = round(ibkr_qty.get(sym, 0.0), 4)
            if abs(sys_q - ibkr_q) <= 0.01:
                matched += 1
            else:
                delta = abs(sys_q - ibkr_q)
                severity = "critical" if delta > 1.0 else "warning"
                warnings.append(ReconciliationWarning(
                    warning_type="position_mismatch", severity=severity,
                    symbol=sym,
                    system_value=str(sys_q),
                    ibkr_value=str(ibkr_q),
                    details=f"{sym}: system={sys_q:.4f} shares, ibkr={ibkr_q:.4f} shares (delta={delta:.4f})",
                ))

        # ── 4. Equity sanity ──────────────────────────────────────────────────
        if ibkr_account.equity <= 0:
            warnings.append(ReconciliationWarning(
                warning_type="equity_non_positive", severity="critical",
                symbol="", system_value="", ibkr_value=str(ibkr_account.equity),
                details=f"IBKR account equity is non-positive: {ibkr_account.equity:.2f}",
            ))

        # ── 5. Build report ───────────────────────────────────────────────────
        if not warnings:
            status = "ok"
        elif any(w.severity == "critical" for w in warnings):
            status = "critical"
        else:
            status = "warnings"

        n_warn = sum(1 for w in warnings if w.severity == "warning")
        n_crit = sum(1 for w in warnings if w.severity == "critical")
        summary = (
            f"{matched} position(s) matched; "
            f"{n_warn} warning(s), {n_crit} critical"
        )

        report = ReconciliationReport(
            run_id=run_id,
            account_id=account_id,
            run_at=run_at,
            status=status,
            matched_count=matched,
            warnings=warnings,
            ibkr_equity=ibkr_account.equity,
            ibkr_cash=ibkr_account.cash,
            summary=summary,
        )
        self._persist(report)
        return report

    def _persist(self, report: ReconciliationReport) -> None:
        try:
            database.save_reconciliation_run(
                run_id=report.run_id,
                run_at=report.run_at,
                account_id=report.account_id,
                status=report.status,
                matched_count=report.matched_count,
                warning_count=report.warning_count,
                critical_count=report.critical_count,
                ibkr_equity=report.ibkr_equity,
                ibkr_cash=report.ibkr_cash,
                summary=report.summary,
            )
            for w in report.warnings:
                database.save_reconciliation_warning(
                    run_id=report.run_id,
                    warning_type=w.warning_type,
                    severity=w.severity,
                    symbol=w.symbol,
                    system_value=w.system_value,
                    ibkr_value=w.ibkr_value,
                    details=w.details,
                )
        except Exception as exc:
            logger.warning("Reconciliation: failed to persist report: %s", exc)
