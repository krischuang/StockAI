"""
Strategy similarity and overfitting detector (Phase 4.9).

candidate_signature() (autonomous/orchestrator.py) only catches *exact*
duplicates re-discovered on the same day. This module adds two things it
doesn't cover:

  1. Near-duplicate / family clustering — RSI_14, RSI_15, RSI_16 on the same
     template+universe are treated as one strategy family, not three
     independent discoveries, using a normalised parameter-distance metric.
  2. Overfitting / data-mining risk scoring — a strategy that only performs
     well at one narrow parameter setting (its close neighbours in the same
     family perform much worse), or that is the lone survivor of a large
     crowd of near-identical variants, is flagged at increasing risk levels.

Not academically rigorous (no false-discovery-rate correction, no proper
clustering algorithm) — intentionally simple, conservative, and auditable:
every score is a plain weighted combination of interpretable components.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

DEFAULT_NEAR_DUPLICATE_DISTANCE_THRESHOLD = 0.15   # param distance below which two candidates are "neighbors"
DEFAULT_OVERCROWDING_FAMILY_SIZE = 5                # family size at which overcrowding_score saturates to 1.0

RISK_LOW = "LOW"
RISK_MEDIUM = "MEDIUM"
RISK_HIGH = "HIGH"
RISK_EXTREME = "EXTREME"


def _parse_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


@dataclass
class OverfittingResult:
    strategy_id: str
    family_key: str
    family_size: int
    near_duplicate_score: float = 0.0
    parameter_sensitivity_score: float = 0.0
    family_overcrowding_score: float = 0.0
    false_discovery_risk_score: float = 0.0
    overfitting_risk_level: str = RISK_LOW
    nearest_neighbor_ids: list[str] = field(default_factory=list)
    lone_survivor_of_crowd: bool = False
    notes: list[str] = field(default_factory=list)
    evaluated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "family_key": self.family_key,
            "family_size": self.family_size,
            "near_duplicate_score": round(self.near_duplicate_score, 4),
            "parameter_sensitivity_score": round(self.parameter_sensitivity_score, 4),
            "family_overcrowding_score": round(self.family_overcrowding_score, 4),
            "false_discovery_risk_score": round(self.false_discovery_risk_score, 4),
            "overfitting_risk_level": self.overfitting_risk_level,
            "nearest_neighbor_ids": self.nearest_neighbor_ids,
            "lone_survivor_of_crowd": self.lone_survivor_of_crowd,
            "notes": self.notes,
            "evaluated_at": self.evaluated_at,
        }


# ── Family key + parameter distance ─────────────────────────────────────────

def compute_family_key(candidate: dict) -> str:
    """
    Coarse family bucket: template + universe + sorted factor names + sorted
    rule *names* (indicator identifiers with their numeric args stripped, so
    RSI_14 and RSI_15 collapse to the same rule shape). Exact parameter
    values are deliberately excluded — that's what parameter distance is for.
    """
    template = candidate.get("template", "") or ""
    universe = candidate.get("universe", "") or ""
    factors = candidate.get("factors")
    if isinstance(factors, str):
        factors = _parse_json(factors)
    factors = factors or []

    rules = candidate.get("rules")
    if isinstance(rules, str):
        rules = _parse_json(rules)
    rules = rules or {}
    rule_shapes = sorted(_strip_numeric_args(r) for r in (rules.get("entry", []) + rules.get("exit", [])))

    return f"{template}|{universe}|{','.join(sorted(factors))}|{','.join(rule_shapes)}"


def _strip_numeric_args(rule_str: str) -> str:
    """'RSI_14 < 30' -> 'RSI_N < N' — collapses parameter values out of a rule string."""
    import re
    return re.sub(r"\d+(\.\d+)?", "N", rule_str)


def compute_param_distance(params_a: dict, params_b: dict) -> float:
    """
    Normalized distance in [0, 1] between two candidates' numeric parameters.
    0.0 = identical numeric params, 1.0 = maximally different (or no shared
    numeric keys and not equal). Non-numeric keys are compared for equality
    only and contribute a full 1.0 mismatch if they differ.
    """
    if not params_a and not params_b:
        return 0.0
    keys = set(params_a) | set(params_b)
    if not keys:
        return 0.0

    diffs: list[float] = []
    for k in keys:
        a, b = params_a.get(k), params_b.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            denom = max(abs(float(a)), abs(float(b)), 1.0)
            diffs.append(min(1.0, abs(float(a) - float(b)) / denom))
        else:
            diffs.append(0.0 if a == b else 1.0)
    return sum(diffs) / len(diffs)


def cluster_family(candidate: dict, population: list[dict]) -> list[dict]:
    """Every population member (including candidate itself) sharing candidate's family_key."""
    key = compute_family_key(candidate)
    return [c for c in population if compute_family_key(c) == key]


# ── Main entrypoint ──────────────────────────────────────────────────────────

def evaluate_overfitting_risk(
    candidate: dict,
    population: list[dict],
    near_duplicate_distance_threshold: float = DEFAULT_NEAR_DUPLICATE_DISTANCE_THRESHOLD,
    overcrowding_family_size: int = DEFAULT_OVERCROWDING_FAMILY_SIZE,
) -> OverfittingResult:
    """
    population: every candidate to compare against (typically every
    strategy_candidates row for the same template, pulled broadly by the
    caller — this function does the template/universe/factor/rule-shape
    narrowing itself via compute_family_key).
    """
    cid = candidate["id"]
    family_key = compute_family_key(candidate)
    family = cluster_family(candidate, population)
    others = [c for c in family if c.get("id") != cid]

    result = OverfittingResult(strategy_id=cid, family_key=family_key, family_size=len(family))

    if not others:
        result.notes.append("No other candidates in this strategy family — nothing to compare against.")
        result.overfitting_risk_level = RISK_LOW
        return result

    cand_params = _params_of(candidate)
    scored_others = []
    for o in others:
        dist = compute_param_distance(cand_params, _params_of(o))
        scored_others.append((dist, o))
    scored_others.sort(key=lambda x: x[0])

    # ── Near-duplicate score: similarity to the single closest family member ──
    closest_dist, closest = scored_others[0]
    result.near_duplicate_score = max(0.0, 1.0 - closest_dist)
    result.nearest_neighbor_ids = [
        o.get("id") for dist, o in scored_others if dist <= near_duplicate_distance_threshold
    ][:10]

    # ── Family overcrowding: more near-duplicate variants => more suspicious ──
    n_near_dupes = len(result.nearest_neighbor_ids)
    result.family_overcrowding_score = min(1.0, n_near_dupes / max(overcrowding_family_size, 1))

    # ── Parameter sensitivity: candidate's edge over its close neighbours ──
    # A strategy that only "works" at one narrow parameter setting will show
    # a large performance gap versus its immediate neighbours in the family.
    neighbor_sharpes = [
        float(o.get("sharpe") or 0.0) for dist, o in scored_others
        if dist <= max(near_duplicate_distance_threshold * 2, 0.01)
    ]
    cand_sharpe = float(candidate.get("sharpe") or 0.0)
    if neighbor_sharpes:
        neighbor_avg = sum(neighbor_sharpes) / len(neighbor_sharpes)
        gap = cand_sharpe - neighbor_avg
        result.parameter_sensitivity_score = _clamp(gap / (abs(cand_sharpe) + 0.5))
    else:
        # No nearby neighbours to compare against at all — can't rule out a
        # narrow peak, so treat conservatively as moderate risk rather than 0.
        result.parameter_sensitivity_score = 0.4
        result.notes.append("No close-parameter neighbours found; sensitivity is a conservative default, not measured.")

    # ── Lone-survivor-of-a-crowd flag ──────────────────────────────────────
    family_passed = [c for c in family if str(c.get("status", "")).startswith("PASSED")]
    result.lone_survivor_of_crowd = len(family) >= overcrowding_family_size and len(family_passed) <= 1
    if result.lone_survivor_of_crowd:
        result.notes.append(
            f"{len(family)} near-identical variants tested, only this one passed — possible data mining."
        )

    # ── Combine into a single false-discovery risk score ───────────────────
    result.false_discovery_risk_score = _clamp(
        0.40 * result.family_overcrowding_score
        + 0.35 * result.parameter_sensitivity_score
        + 0.25 * result.near_duplicate_score
        + (0.15 if result.lone_survivor_of_crowd else 0.0)
    )

    if result.false_discovery_risk_score >= 0.75:
        result.overfitting_risk_level = RISK_EXTREME
    elif result.false_discovery_risk_score >= 0.5:
        result.overfitting_risk_level = RISK_HIGH
    elif result.false_discovery_risk_score >= 0.25:
        result.overfitting_risk_level = RISK_MEDIUM
    else:
        result.overfitting_risk_level = RISK_LOW

    return result


def _params_of(candidate: dict) -> dict:
    params = candidate.get("params")
    if isinstance(params, str):
        params = _parse_json(params)
    return params or {}


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))
