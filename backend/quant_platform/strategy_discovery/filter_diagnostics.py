"""Aggregated filter diagnostics for strategy discovery runs.

Provides:
- compute_rejection_summary  — grouped failure counts across all candidates
- get_closest_to_passing     — top-N failed candidates nearest to all thresholds
- compute_relaxed_preview    — what-if analysis under 5 threshold relaxation scenarios
"""
from __future__ import annotations

import json

from .definitions import DEFAULT_FILTER_CONFIG, PeriodResult
from .filter_engine import apply_filters

# Map stored rule_name → rejection_summary key
_RULE_TO_SUMMARY_KEY: dict[str, str] = {
    "min_trades":            "failed_by_min_trades",
    "max_drawdown":          "failed_by_max_drawdown",
    "min_oos_sharpe":        "failed_by_min_oos_sharpe",
    "min_profit_factor":     "failed_by_min_profit_factor",
    "oos_return":            "failed_by_oos_return",
    "min_stocks":            "failed_by_multi_stock",
    "recent_3m":             "failed_by_recent_3m",
    "oos_sharpe_stability":  "failed_by_oos_sharpe_stability",
}

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _parse_json(value: object) -> list | dict:
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str) and value:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return []


def _period_from_dict(d: dict, period: str) -> PeriodResult:
    return PeriodResult(
        period=period,
        start=d.get("start", ""),
        end=d.get("end", ""),
        total_return=d.get("total_return", 0.0),
        cagr=d.get("cagr", 0.0),
        sharpe=d.get("sharpe", 0.0),
        max_drawdown=d.get("max_drawdown", 0.0),
        num_trades=d.get("num_trades", 0),
        win_rate=d.get("win_rate", 0.0),
        profit_factor=d.get("profit_factor", 0.0),
    )


def _rebuild_period_results(candidate: dict) -> dict[str, PeriodResult]:
    pm = _parse_json(candidate.get("period_metrics") or {})
    results: dict[str, PeriodResult] = {}
    for p in ("train", "validation", "oos"):
        d = pm.get(p) if isinstance(pm, dict) else {}
        if d:
            results[p] = _period_from_dict(d, p)
    return results


# ── Public API ────────────────────────────────────────────────────────────────


def compute_rejection_summary(candidates: list[dict]) -> dict:
    """Return grouped failure counts and aggregate stats for a set of candidates."""
    counts: dict[str, int] = {v: 0 for v in _RULE_TO_SUMMARY_KEY.values()}
    # Also count warning-only failures separately
    warning_counts: dict[str, int] = {}

    total_failed_rules = 0
    candidates_with_diagnostics = 0

    for c in candidates:
        if c.get("filter_passed"):
            continue
        diags = _parse_json(c.get("filter_failure_reasons"))
        if not isinstance(diags, list) or not diags:
            continue
        failed_rules = [r for r in diags if not r.get("passed", True)]
        if not failed_rules:
            continue
        hard_failures = [r for r in failed_rules if not r.get("is_warning", False)]
        total_failed_rules += len(hard_failures)
        candidates_with_diagnostics += 1
        for r in hard_failures:
            key = _RULE_TO_SUMMARY_KEY.get(r.get("rule_name", ""))
            if key:
                counts[key] += 1
        for r in [r for r in failed_rules if r.get("is_warning", False)]:
            wkey = r.get("rule_name", "")
            warning_counts[wkey] = warning_counts.get(wkey, 0) + 1

    total            = len(candidates)
    passed_clean     = sum(1 for c in candidates if c.get("candidate_classification") == "PASSED_FILTER")
    passed_warnings  = sum(1 for c in candidates if c.get("candidate_classification") == "PASSED_WITH_WARNINGS")
    passed           = sum(1 for c in candidates if c.get("filter_passed"))
    failed           = total - passed
    avg_failed = (
        round(total_failed_rules / candidates_with_diagnostics, 2)
        if candidates_with_diagnostics else 0.0
    )

    return {
        **counts,
        "warning_counts":                 warning_counts,
        "total_generated":                total,
        "total_passed":                   passed,
        "total_passed_clean":             passed_clean,
        "total_passed_with_warnings":     passed_warnings,
        "total_failed":                   failed,
        "avg_failed_rules_per_candidate": avg_failed,
    }


def get_closest_to_passing(candidates: list[dict], n: int = 10) -> list[dict]:
    """
    Return the top-N failed candidates ranked by proximity to passing.
    Candidates with fewer failed rules and smaller per-rule deficits rank first.
    """
    failed = [c for c in candidates if not c.get("filter_passed")]

    scored: list[tuple[float, dict]] = []
    for c in failed:
        diags = _parse_json(c.get("filter_failure_reasons"))
        if not isinstance(diags, list):
            diags = []

        failed_rules = [r for r in diags if not r.get("passed", True)]
        n_failed     = len(failed_rules)
        total_margin = sum(r.get("margin_to_pass", -999.0) for r in failed_rules)

        # Closeness: fewer failures dominates; tie-break by least-negative total margin
        closeness = -n_failed * 1_000 + (total_margin if n_failed else 0.0)

        # Primary failure = most critical/most negative among failed rules
        primary_rule = None
        primary_margin = None
        if failed_rules:
            worst = min(
                failed_rules,
                key=lambda r: (
                    _SEVERITY_ORDER.get(r.get("severity", "medium"), 9),
                    r.get("margin_to_pass", -999.0),
                ),
            )
            primary_rule   = worst.get("rule_name")
            primary_margin = worst.get("margin_to_pass")

        oos_m   = _parse_json(c.get("oos_metrics")   or {})
        train_m = _parse_json(c.get("train_metrics") or {})

        entry = {
            "candidate_id":          c["id"],
            "strategy_name":         c.get("name"),
            "universe":              c.get("universe"),
            "score":                 round(c.get("ranking_score") or 0.0, 4),
            "failed_rule_count":     n_failed,
            "primary_failure_reason": primary_rule,
            "margin_to_pass":        round(primary_margin, 4) if primary_margin is not None else None,
            "sharpe":                c.get("sharpe"),
            "profit_factor":         c.get("profit_factor"),
            "trade_count":           c.get("num_trades"),
            "max_drawdown":          c.get("max_drawdown"),
            "oos_return":            oos_m.get("total_return") if isinstance(oos_m, dict) else None,
            "oos_sharpe":            oos_m.get("sharpe")       if isinstance(oos_m, dict) else None,
            "train_sharpe":          train_m.get("sharpe")     if isinstance(train_m, dict) else None,
        }
        scored.append((closeness, entry))

    scored.sort(key=lambda x: -x[0])
    return [entry for _, entry in scored[:n]]


# Relaxed threshold scenarios — do NOT mutate DEFAULT_FILTER_CONFIG
_RELAXED_SCENARIOS: dict[str, dict] = {
    "A": {"min_oos_sharpe": 0.7},
    "B": {"oos_sharpe_stability_ratio": 0.3},
    "C": {"min_profit_factor": 1.1},
    "D": {"min_trades": 20},
    "E": {"min_oos_sharpe": 0.7, "oos_sharpe_stability_ratio": 0.3, "min_profit_factor": 1.1},
}


def compute_relaxed_preview(
    candidates: list[dict],
    base_config: dict | None = None,
) -> dict[str, dict]:
    """
    For each relaxed scenario, re-apply filters (in memory only) to the failed
    candidates and report how many would newly pass.

    Production thresholds are never mutated.  Candidate status in the DB is
    never changed.
    """
    base = {**DEFAULT_FILTER_CONFIG, **(base_config or {})}
    failed = [c for c in candidates if not c.get("filter_passed")]

    results: dict[str, dict] = {}

    for scenario_name, overrides in _RELAXED_SCENARIOS.items():
        scenario_cfg = {**base, **overrides}

        newly_passing_ids: list[str] = []
        remaining_failures: dict[str, int] = {}

        for c in failed:
            full_m = _parse_json(c.get("full_metrics") or {})
            period_results = _rebuild_period_results(c)

            res = apply_filters(
                full_metrics     = full_m if isinstance(full_m, dict) else {},
                period_results   = period_results,
                n_stocks_tested  = c.get("n_stocks_tested", 0),
                recent_3m_return = c.get("recent_3m_return", 0.0),
                config           = scenario_cfg,
            )

            if res.passed:
                newly_passing_ids.append(c["id"])
            else:
                for r in res.filter_diagnostics:
                    if not r.passed:
                        remaining_failures[r.rule_name] = (
                            remaining_failures.get(r.rule_name, 0) + 1
                        )

        top_failures = sorted(
            remaining_failures.items(), key=lambda x: -x[1]
        )[:5]

        results[scenario_name] = {
            "scenario":                     scenario_name,
            "config_changes":               overrides,
            "would_pass_count":             len(newly_passing_ids),
            "newly_passing_candidate_ids":  newly_passing_ids,
            "remaining_top_failure_reasons": [
                {"rule_name": r, "count": cnt} for r, cnt in top_failures
            ],
        }

    return results
