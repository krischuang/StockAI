"""Strategy ranking engine.

Default scoring formula
───────────────────────
  Score = 0.30 × Sharpe score
        + 0.25 × Return score
        + 0.20 × Drawdown control score
        + 0.15 × Stability score
        + 0.10 × Recent performance score

All component scores are normalised to [0, 1].
All weights are configurable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .definitions import DEFAULT_RANKING_WEIGHTS, PeriodResult


@dataclass
class RankScore:
    total:           float
    sharpe_score:    float
    return_score:    float
    drawdown_score:  float
    stability_score: float
    recent_score:    float

    def to_dict(self) -> dict:
        return {
            "total":           round(self.total,           4),
            "sharpe_score":    round(self.sharpe_score,    4),
            "return_score":    round(self.return_score,    4),
            "drawdown_score":  round(self.drawdown_score,  4),
            "stability_score": round(self.stability_score, 4),
            "recent_score":    round(self.recent_score,    4),
        }


def score_candidate(
    full_metrics:    dict,
    period_results:  dict[str, PeriodResult],
    recent_3m_return: float,
    weights: dict | None = None,
) -> RankScore:
    """Return a RankScore for a strategy candidate."""
    w = {**DEFAULT_RANKING_WEIGHTS, **(weights or {})}

    # Sharpe score: 0 → 0,  ≥3 → 1
    sharpe_score = float(np.clip(full_metrics.get("sharpe", 0.0) / 3.0, 0.0, 1.0))

    # Return score: CAGR 0% → 0,  ≥50% → 1
    return_score = float(np.clip(full_metrics.get("cagr", 0.0) / 0.50, 0.0, 1.0))

    # Drawdown score: 0% DD → 1,  ≥25% DD → 0
    max_dd = abs(full_metrics.get("max_drawdown", 1.0))
    drawdown_score = float(np.clip(1.0 - max_dd / 0.25, 0.0, 1.0))

    # Stability: how consistent is Sharpe across train / validation / oos
    period_sharpes = [
        pr.sharpe
        for name in ("train", "validation", "oos")
        if (pr := period_results.get(name)) and pr.sharpe != 0.0
    ]
    if len(period_sharpes) >= 2:
        mean_sh = float(np.mean(period_sharpes))
        std_sh  = float(np.std(period_sharpes))
        stability_score = float(np.clip(1.0 - std_sh / (abs(mean_sh) + 0.5), 0.0, 1.0))
    else:
        stability_score = 0.3  # not enough periods to judge

    # Recent score: −20% → 0,  ≥+20% → 1
    recent_score = float(np.clip((recent_3m_return + 0.20) / 0.40, 0.0, 1.0))

    total = (
        w["sharpe"]    * sharpe_score
        + w["return"]    * return_score
        + w["drawdown"]  * drawdown_score
        + w["stability"] * stability_score
        + w["recent"]    * recent_score
    )

    return RankScore(
        total           = total,
        sharpe_score    = sharpe_score,
        return_score    = return_score,
        drawdown_score  = drawdown_score,
        stability_score = stability_score,
        recent_score    = recent_score,
    )


def rank_candidates(candidates: list[dict], weights: dict | None = None) -> list[dict]:
    """
    Sort passed candidates by ranking_score descending; assign integer rank.
    Returns the same list mutated in place.
    """
    scored = [c for c in candidates if c.get("ranking_score") is not None]
    scored.sort(key=lambda c: c.get("ranking_score", 0.0), reverse=True)
    for i, c in enumerate(scored):
        c["rank"] = i + 1
    return scored
