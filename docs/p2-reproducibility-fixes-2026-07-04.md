# P2 Reproducibility Fixes — 2026-07-04

**Scope:** the P2 reproducibility findings from the [Platform Health Audit — 2026-07-04](platform-health-audit-2026-07-04.md). P1 (kill switch) and P3 (market hours) deliberately untouched.
**Result:** full suite green at **527 passed, 8 deselected** (baseline 521; the 6 new tests account for the increase).

---

## What was non-deterministic

- `factor_discovery/engine.py::_monte_carlo_ruin` bootstrapped with the unseeded global `np.random.randint`. Its output feeds `compute_ranking_score` (10% robustness weight), the `> 0.20` "High ruin probability" warning, and the accept/reject decision — so factor rankings could differ between identical reruns.
- `research/walk_forward_cluster.py::_mc_ruin_fast` had the same pattern; mean ruin drives the cluster `robustness_score` and the "Monte Carlo ruin probability exceeds threshold" rejection reason.
- `analytics/after_cost_performance.py` anchored fallback synthetic dates at `pd.Timestamp.utcnow()` when all trade exit dates were unparseable, making after-cost Sharpe vary with wall-clock time.

## Files changed

- **`quant_platform/factor_discovery/engine.py`** — `_monte_carlo_ruin` now takes `seed: int = 42` and samples from a local `np.random.default_rng(seed)`, matching the established pattern in `research/monte_carlo.py`.
- **`quant_platform/research/walk_forward_cluster.py`** — same change to `_mc_ruin_fast`.
- **`quant_platform/analytics/after_cost_performance.py`** — fallback dates now anchor to a new module constant `FALLBACK_DATE_ANCHOR = pd.Timestamp("2020-01-01")` instead of `utcnow()`.
- **`quant_platform/tests/test_reproducibility.py`** (new, 6 tests) — proves:
  - identical curves give identical ruin probabilities in both helpers;
  - the >0.20 warning condition is stable across three reruns;
  - `compute_ranking_score` is stable;
  - `WalkForwardClusterValidator._aggregate` produces identical `rejection_reasons`/`passed`/`robustness_score` when ruin is recomputed per run (using a curve calibrated to ruin ≈ 0.26/0.28, deliberately above both the 0.20 warning and 0.15 rejection thresholds so the warning path is genuinely exercised);
  - `_build_result` yields identical after-cost Sharpe/Sortino/drawdown when every exit date is unparseable.

## Why the seed strategy is safe

The seed selects one realization of bootstrap resampling noise — it doesn't bias the estimator, and no strategy logic, thresholds, or historical data changed. Using a *local* `default_rng` instance (rather than seeding the global `np.random` state) means no other consumer of the global RNG is affected. Each call is independently deterministic, so results don't depend on call order across a batch run.

## Remaining risk

Ruin probabilities computed before this change will differ slightly from post-change values (a fixed draw vs. a random one from the same distribution) — anything comparing stored pre-fix `mc_ruin_prob` values against fresh reruns will see one-time small deltas near thresholds.

Untouched, per the task constraints:

- the P1 kill-switch gaps;
- the unguarded `DELETE /api/paper-trading/sessions/{id}` endpoint (P2 integrity);
- the P3 market-hours/DST issue, including the two remaining `utcnow()` call sites in `safety.py` and `ibkr_paper_pipeline.py`.

A pre-existing pandas `UserWarning` about date-format inference on the fallback path was left as-is — cosmetic and out of scope.
