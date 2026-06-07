"""
Alpha quality scorer.

Composite score = 0.35 * Sharpe + 0.25 * Drawdown + 0.20 * Stability
               + 0.10 * Turnover + 0.10 * Simplicity
"""

from __future__ import annotations

from .formula import Node


def compute_quality_score(metrics: dict, complexity: int) -> float:
    """Return a quality score in [0, 1].  Higher is better."""
    sharpe    = float(metrics.get("sharpe_ratio", 0.0) or 0.0)
    max_dd    = float(metrics.get("max_drawdown_pct", -100.0) or -100.0)
    stability = float(metrics.get("stability_score", 0.0) or 0.0)
    ann_to    = float(metrics.get("annual_turnover", 10.0) or 10.0)

    # Normalise each to [0, 1]
    sharpe_score    = min(1.0, max(0.0, sharpe / 3.0))
    dd_score        = min(1.0, max(0.0, 1.0 - abs(max_dd) / 50.0))
    stability_score = min(1.0, max(0.0, stability))
    turnover_score  = min(1.0, max(0.0, 1.0 - ann_to / 10.0))
    simplicity_score = min(1.0, max(0.0, 1.0 - complexity / 15.0))

    score = (
        0.35 * sharpe_score
        + 0.25 * dd_score
        + 0.20 * stability_score
        + 0.10 * turnover_score
        + 0.10 * simplicity_score
    )
    return round(score, 4)


def rank_alphas(candidates: list[dict]) -> list[dict]:
    """Sort candidate dicts by quality_score DESC and assign ranks."""
    sorted_c = sorted(candidates, key=lambda c: c.get("quality_score") or 0, reverse=True)
    for i, c in enumerate(sorted_c):
        c["quality_rank"] = i + 1
    return sorted_c
