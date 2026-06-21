"""Strategy filtering engine — rejects weak or unreliable strategy candidates.

Default rejection rules (all configurable)
───────────────────────────────────────────
  1. Total trades < 30               — insufficient statistical sample
  2. Max drawdown > 25%              — too risky
  3. Sharpe ratio < 1.0              — risk-adjusted return too low
  4. Profit factor < 1.2             — not enough edge above breakeven
  5. OOS return ≤ 0                  — fails real-world validation
  6. Works on < 2 stocks             — not generalisable
  7. Recent 3M return < −10%         — recent deterioration
  8. OOS Sharpe < 50% of train Sharpe — look-ahead overfitting signal
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .definitions import DEFAULT_FILTER_CONFIG, PeriodResult


@dataclass
class FilterResult:
    passed:            bool
    rejection_reasons: list[str] = field(default_factory=list)
    pass_reasons:      list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed":            self.passed,
            "rejection_reasons": self.rejection_reasons,
            "pass_reasons":      self.pass_reasons,
        }


def apply_filters(
    full_metrics:    dict,
    period_results:  dict[str, PeriodResult],
    n_stocks_tested: int,
    recent_3m_return: float,
    config: dict | None = None,
) -> FilterResult:
    """
    Apply all filter rules.  Returns FilterResult with per-rule explanations.
    All thresholds come from config (falls back to DEFAULT_FILTER_CONFIG).
    """
    cfg = {**DEFAULT_FILTER_CONFIG, **(config or {})}

    rejections: list[str] = []
    passes:     list[str] = []

    def _check(failed: bool, reject_msg: str, pass_msg: str) -> None:
        (rejections if failed else passes).append(
            reject_msg if failed else pass_msg
        )

    # ── 1. Minimum trades ──────────────────────────────────────────────────────
    n_trades = full_metrics.get("total_trades", 0)
    _check(
        n_trades < cfg["min_trades"],
        f"Insufficient trades: {n_trades} < {cfg['min_trades']} required",
        f"Sufficient trades: {n_trades}",
    )

    # ── 2. Max drawdown ────────────────────────────────────────────────────────
    max_dd = abs(full_metrics.get("max_drawdown", 1.0))
    _check(
        max_dd > cfg["max_drawdown"],
        f"Drawdown too high: {max_dd:.1%} > {cfg['max_drawdown']:.1%} limit",
        f"Drawdown controlled: {max_dd:.1%}",
    )

    # ── 3. Sharpe ratio ────────────────────────────────────────────────────────
    sharpe = full_metrics.get("sharpe", 0.0)
    _check(
        sharpe < cfg["min_sharpe"],
        f"Sharpe too low: {sharpe:.2f} < {cfg['min_sharpe']:.1f}",
        f"Strong Sharpe: {sharpe:.2f}",
    )

    # ── 4. Profit factor ───────────────────────────────────────────────────────
    pf = full_metrics.get("profit_factor", 0.0)
    _check(
        pf < cfg["min_profit_factor"],
        f"Profit factor too low: {pf:.2f} < {cfg['min_profit_factor']:.1f}",
        f"Solid profit factor: {pf:.2f}",
    )

    # ── 5. OOS return ──────────────────────────────────────────────────────────
    oos = period_results.get("oos")
    if oos is not None:
        _check(
            oos.total_return <= cfg["min_oos_return"],
            f"Negative OOS return: {oos.total_return:.1%}",
            f"Positive OOS return: {oos.total_return:.1%}",
        )
    else:
        rejections.append("No out-of-sample period data available")

    # ── 6. Multi-stock requirement ─────────────────────────────────────────────
    _check(
        n_stocks_tested < cfg["min_stocks"],
        f"Works on only {n_stocks_tested} stock(s); need ≥{cfg['min_stocks']}",
        f"Generalises across {n_stocks_tested} stocks",
    )

    # ── 7. Recent 3-month performance ──────────────────────────────────────────
    _check(
        recent_3m_return < cfg["max_recent_3m_loss"],
        f"Recent 3M strongly negative: {recent_3m_return:.1%}",
        f"Recent 3M acceptable: {recent_3m_return:.1%}",
    )

    # ── 8. OOS Sharpe stability vs training ────────────────────────────────────
    train = period_results.get("train")
    if train and oos and train.sharpe > 0.1:
        ratio = oos.sharpe / train.sharpe
        _check(
            ratio < 0.5,
            f"OOS Sharpe collapsed vs training: "
            f"{oos.sharpe:.2f} vs {train.sharpe:.2f} ({ratio:.0%} ratio)",
            f"Sharpe stable across periods: train={train.sharpe:.2f}, oos={oos.sharpe:.2f}",
        )

    return FilterResult(
        passed=len(rejections) == 0,
        rejection_reasons=rejections,
        pass_reasons=passes,
    )
