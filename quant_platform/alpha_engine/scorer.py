"""
Alpha quality scorer.

Quality score formula (spec-defined):
  score = 0.30 × sharpe
        + 0.20 × sortino
        + 0.15 × calmar
        + 0.15 × robustness
        + 0.10 × stability
        + 0.10 × net_profitability

Each component is normalised to [0, 1] before weighting.
"""

from __future__ import annotations


def compute_quality_score(metrics: dict, complexity: int = 0) -> float:
    """Return a quality score in [0, 1].  Higher is better."""
    sharpe    = float(metrics.get("sharpe_ratio", 0.0) or 0.0)
    sortino   = float(metrics.get("sortino_ratio", 0.0) or 0.0)
    calmar    = float(metrics.get("calmar_ratio", 0.0) or 0.0)
    stability = float(metrics.get("stability_score", 0.0) or 0.0)
    win_rate  = float(metrics.get("win_rate", 0.0) or 0.0)
    pf        = float(metrics.get("profit_factor", 1.0) or 1.0)
    max_dd    = float(metrics.get("max_drawdown_pct", -100.0) or -100.0)

    # Normalise each component to [0, 1]
    sharpe_n      = _clamp(sharpe / 3.0)
    sortino_n     = _clamp(sortino / 4.0)
    calmar_n      = _clamp(calmar / 2.0)

    # Robustness: composite of low drawdown + profit factor
    dd_score      = _clamp(1.0 - abs(max_dd) / 50.0)
    pf_score      = _clamp((pf - 1.0) / 2.0)          # PF=1 → 0, PF=3 → 1
    robustness_n  = 0.6 * dd_score + 0.4 * pf_score

    stability_n   = _clamp(stability)
    profitability_n = _clamp(win_rate)                 # 0.5 = breakeven, 1.0 = perfect

    score = (
        0.30 * sharpe_n
        + 0.20 * sortino_n
        + 0.15 * calmar_n
        + 0.15 * robustness_n
        + 0.10 * stability_n
        + 0.10 * profitability_n
    )
    return round(score, 4)


def rank_alphas(candidates: list[dict]) -> list[dict]:
    """Sort candidate dicts by quality_score DESC and assign ranks."""
    sorted_c = sorted(candidates, key=lambda c: c.get("quality_score") or 0, reverse=True)
    for i, c in enumerate(sorted_c):
        c["quality_rank"] = i + 1
    return sorted_c


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))
