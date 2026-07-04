# P2 Paper-History Immutability Fix — 2026-07-04

**Scope:** finding 4 of the [Platform Health Audit — 2026-07-04](platform-health-audit-2026-07-04.md): `DELETE /api/paper-trading/sessions/{id}` hard-deleted a session plus all its trades/orders/signals/equity with no guard, contradicting the "paper history is immutable" doctrine. P1 (kill switch) and P3 (market hours/DST) deliberately untouched; no reproducibility logic changed.
**Result:** full suite green at **544 passed, 8 deselected** (baseline 527; the 17 new tests account for the increase).

---

## What changed

The endpoint is now a **guarded soft-delete**. Hard deletion is no longer reachable from the API.

1. **Schema** — `_upgrade_schema_pt_v2` adds nullable `deleted_at` / `deleted_reason` to `paper_trading_sessions` via the established `_add_column_if_missing` pattern. Migration risk: none in practice — SQLite `ALTER TABLE ADD COLUMN` is metadata-only, the upgrade is idempotent, and existing rows read `NULL` (= live). No historical rows are rewritten.
2. **Reference guard** — `database.get_paper_session_references(session_id)` counts promotion/audit records that reference the session:
   - direct: `autonomous_recommendations.session_id`; session-id `LIKE` scans over `autonomous_candidate_events.metadata_json` and `autonomous_job_steps.result` (pipeline records embed session ids in JSON);
   - candidate-scoped (conservative — these records store only `strategy_id`/`candidate_id` and were computed from whichever of the candidate's sessions was newest at evaluation time, so any such record freezes **all** of that candidate's sessions): gate/promotion candidate events (`PAPER_GATE_*`, `PROMOTED_TO_*`, `PROFITABILITY_*`, `LIVE_READ*`, `IBKR_PAPER_*`, `SHADOW_*`), `live_readiness_stages`, `readiness_reports`, `profitability_validations`, `shadow_sessions`, `lifecycle_transitions`.
3. **Endpoint behavior** (`api/paper_trading_router.py`):
   - referenced session → **409** with `{"error": "deletion_blocked", "references": {...}, "message": ...}` explaining that the session is promotion/audit evidence and listing every referencing source with counts;
   - unreferenced session (manual/demo) → **200**, soft-deleted; trades/orders/signals/positions/equity are never touched;
   - repeat delete → 200 with `already_deleted: true` (idempotent); `run-step` and `PUT /status` on a deleted session → **410**;
   - `GET /sessions` hides deleted sessions unless `include_deleted=true`; `GET /sessions/{id}` still returns the row so history stays inspectable.
4. **Query hygiene** — `get_paper_sessions`, `get_paper_sessions_for_candidate` (orchestrator idempotency + readiness/profitability inputs), and `get_paper_stats` exclude soft-deleted sessions by default. Since only unreferenced sessions can ever be soft-deleted, no gate/readiness/profitability input can lose evidence this way.
5. **Defense in depth** — the old hard-delete `database.delete_paper_session` remains as a maintenance-only helper but now raises `ValueError` if the session is referenced.

## Tests (`test_paper_trading.py::TestPaperHistoryImmutability`, 17 new/updated)

- deletion blocked (409 + intact row/history) for each reference source: recommendation, gate pass, gate fail, event-metadata session id, job-step result, readiness stage, readiness report, profitability validation, shadow session, lifecycle transition;
- 409 body carries a nonempty `references` breakdown and an explanatory message;
- referenced sessions keep trades/orders/equity after a blocked delete; hard-delete helper refuses referenced sessions;
- unreferenced sessions soft-delete: hidden from listings/stats/candidate lookups, history preserved, idempotent second delete, 410 on run-step/status-update, `include_deleted=true` reveals them.

## Remaining risks / notes

- **No auth on the endpoint** — deliberately out of scope per task constraints ("no broad authentication changes"); the reference guard limits blast radius to genuinely unreferenced sessions.
- The candidate-scoped guard is conservative: once a candidate has any gate/readiness/profitability/promotion record, even its brand-new manual demo sessions become undeletable. Correct for evidence preservation, but operators cleaning up demos should use fresh candidates.
- The `LIKE '%<session-id>%'` scans are unindexed full scans of the pipeline tables — fine for a rare interactive delete, not for bulk operations.
- Soft-deleted sessions still occupy the DB; there is no purge job (intentional — purging referenced history is exactly what this fix prevents).
