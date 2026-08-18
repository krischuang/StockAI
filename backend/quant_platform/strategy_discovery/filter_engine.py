"""Strategy filtering engine — OOS-first validation.

Candidate classification
────────────────────────
  PASSED_FILTER         — all hard rules pass, no warnings triggered
  PASSED_WITH_WARNINGS  — all hard rules pass, but soft warnings triggered
                          (weak train or full-period Sharpe); requires human review
                          before auto-promotion; never auto-promoted by Autonomous OS
  FAILED_FILTER         — at least one hard rule failed

Hard-failure rules (all configurable)
──────────────────────────────────────
  1. Total trades < min_trades              — insufficient statistical sample
  2. Max drawdown > max_drawdown            — too risky
  3. OOS Sharpe < min_oos_sharpe            — primary Sharpe gate (OOS period only)
  4. Profit factor < min_profit_factor      — not enough edge above breakeven
  5. OOS return ≤ min_oos_return            — fails real-world validation
  6. Works on < min_stocks stocks           — not generalisable
  7. Recent 3M return < max_recent_3m_loss  — recent deterioration
  8. OOS Sharpe < ratio × train Sharpe      — look-ahead overfitting signal
  9. (optional) Full-period Sharpe ≤ 0      — require_positive_full_period_sharpe=True
 10. (optional) Train Sharpe ≤ 0            — require_positive_train_sharpe=True

Warning rules (never hard-fail; only produce PASSED_WITH_WARNINGS)
───────────────────────────────────────────────────────────────────
  W1. Full-period Sharpe < min_full_period_sharpe_warning
  W2. Train Sharpe < min_train_sharpe_warning
  W3. Regime sensitivity: OOS Sharpe strong, train Sharpe weak
      (strategy may be a recent-regime artefact, not long-term robust)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .definitions import DEFAULT_FILTER_CONFIG, PeriodResult

# ── Per-rule result ───────────────────────────────────────────────────────────


@dataclass
class FilterRuleResult:
    rule_name:      str
    actual_value:   float | None
    required_value: float
    margin_to_pass: float   # positive = headroom; negative = deficit
    passed:         bool
    severity:       str     # "low" | "medium" | "high" | "critical"
    is_warning:     bool = False   # True → soft warning, not hard failure

    def to_dict(self) -> dict:
        return {
            "rule_name":      self.rule_name,
            "actual_value":   round(self.actual_value, 4) if self.actual_value is not None else None,
            "required_value": round(self.required_value, 4),
            "margin_to_pass": round(self.margin_to_pass, 4),
            "passed":         self.passed,
            "severity":       self.severity,
            "is_warning":     self.is_warning,
        }


def _severity(margin: float, scale: float, is_warning: bool = False) -> str:
    if margin >= 0:
        return "low"
    if is_warning:
        return "medium"   # warnings are never "critical"
    pct_off = abs(margin) / max(abs(scale), 1e-6)
    if pct_off > 0.50:
        return "critical"
    if pct_off > 0.20:
        return "high"
    return "medium"

# ── Filter result ─────────────────────────────────────────────────────────────


@dataclass
class FilterResult:
    passed:             bool                     # True when no hard failures
    rejection_reasons:  list[str]                = field(default_factory=list)
    pass_reasons:       list[str]                = field(default_factory=list)
    filter_diagnostics: list[FilterRuleResult]   = field(default_factory=list)
    warning_reasons:    list[str]                = field(default_factory=list)

    # ── Derived properties ────────────────────────────────────────────────────

    @property
    def hard_failures(self) -> list[FilterRuleResult]:
        return [r for r in self.filter_diagnostics if not r.passed and not r.is_warning]

    @property
    def warnings(self) -> list[FilterRuleResult]:
        return [r for r in self.filter_diagnostics if not r.passed and r.is_warning]

    @property
    def classification(self) -> str:
        if self.hard_failures:
            return "FAILED_FILTER"
        if self.warnings:
            return "PASSED_WITH_WARNINGS"
        return "PASSED_FILTER"

    @property
    def primary_failure_reason(self) -> str | None:
        if not self.hard_failures:
            return None
        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        worst = min(
            self.hard_failures,
            key=lambda r: (sev_order.get(r.severity, 9), r.margin_to_pass),
        )
        return worst.rule_name

    @property
    def primary_warning_reason(self) -> str | None:
        if not self.warnings:
            return None
        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        worst = min(
            self.warnings,
            key=lambda r: (sev_order.get(r.severity, 9), r.margin_to_pass),
        )
        return worst.rule_name

    @property
    def regime_sensitivity_warning(self) -> bool:
        """True when OOS is strong but train Sharpe is weak — possible regime artefact."""
        return any(
            r.rule_name in ("min_train_sharpe_warning", "regime_sensitivity")
            and not r.passed
            for r in self.filter_diagnostics
        )

    def to_dict(self) -> dict:
        return {
            "passed":                   self.passed,
            "classification":           self.classification,
            "rejection_reasons":        self.rejection_reasons,
            "pass_reasons":             self.pass_reasons,
            "warning_reasons":          self.warning_reasons,
            "filter_diagnostics":       [r.to_dict() for r in self.filter_diagnostics],
            "primary_failure_reason":   self.primary_failure_reason,
            "primary_warning_reason":   self.primary_warning_reason,
            "regime_sensitivity_warning": self.regime_sensitivity_warning,
        }

# ── Main filter function ──────────────────────────────────────────────────────


def apply_filters(
    full_metrics:     dict,
    period_results:   dict[str, PeriodResult],
    n_stocks_tested:  int,
    recent_3m_return: float,
    config: dict | None = None,
) -> FilterResult:
    """
    Apply all filter rules.  Returns a FilterResult with:
      - structured per-rule diagnostics (hard failures + warnings)
      - classification: PASSED_FILTER | PASSED_WITH_WARNINGS | FAILED_FILTER

    Thresholds fall back to DEFAULT_FILTER_CONFIG when not in config.
    """
    cfg = {**DEFAULT_FILTER_CONFIG, **(config or {})}

    rejections:  list[str] = []
    passes:      list[str] = []
    warn_msgs:   list[str] = []
    diagnostics: list[FilterRuleResult] = []

    def _hard(
        rule_name: str, failed: bool,
        actual: float | None, required: float, margin: float,
        reject_msg: str, pass_msg: str,
    ) -> None:
        sev = _severity(margin, required)
        diagnostics.append(FilterRuleResult(
            rule_name=rule_name, actual_value=actual, required_value=required,
            margin_to_pass=margin, passed=not failed, severity=sev, is_warning=False,
        ))
        (rejections if failed else passes).append(reject_msg if failed else pass_msg)

    def _warn(
        rule_name: str, triggered: bool,
        actual: float | None, required: float, margin: float,
        warn_msg: str, ok_msg: str,
    ) -> None:
        sev = _severity(margin, required, is_warning=True)
        diagnostics.append(FilterRuleResult(
            rule_name=rule_name, actual_value=actual, required_value=required,
            margin_to_pass=margin, passed=not triggered, severity=sev, is_warning=True,
        ))
        if triggered:
            warn_msgs.append(warn_msg)
        else:
            passes.append(ok_msg)

    # ── Convenience: pull frequently-used period results ──────────────────────
    train = period_results.get("train")
    oos   = period_results.get("oos")

    oos_sharpe   = float(oos.sharpe   if oos   else 0.0)
    train_sharpe = float(train.sharpe if train else 0.0)
    full_sharpe  = float(full_metrics.get("sharpe", 0.0))

    # ═══════════════════════════ HARD FAILURE RULES ═══════════════════════════

    # ── 1. Minimum trades ─────────────────────────────────────────────────────
    n_trades    = full_metrics.get("total_trades", 0)
    req_trades  = cfg["min_trades"]
    _hard(
        "min_trades", n_trades < req_trades,
        float(n_trades), float(req_trades), float(n_trades - req_trades),
        f"Insufficient trades: {n_trades} < {req_trades} required",
        f"Sufficient trades: {n_trades}",
    )

    # ── 2. Max drawdown ───────────────────────────────────────────────────────
    max_dd  = abs(full_metrics.get("max_drawdown", 1.0))
    req_dd  = cfg["max_drawdown"]
    _hard(
        "max_drawdown", max_dd > req_dd,
        round(max_dd, 4), req_dd, round(req_dd - max_dd, 4),
        f"Drawdown too high: {max_dd:.1%} > {req_dd:.1%} limit",
        f"Drawdown controlled: {max_dd:.1%}",
    )

    # ── 3. OOS Sharpe (primary Sharpe gate) ───────────────────────────────────
    req_oos_sh = cfg["min_oos_sharpe"]
    _hard(
        "min_oos_sharpe", oos_sharpe < req_oos_sh,
        round(oos_sharpe, 4), req_oos_sh, round(oos_sharpe - req_oos_sh, 4),
        f"OOS Sharpe too low: {oos_sharpe:.2f} < {req_oos_sh:.1f}",
        f"Strong OOS Sharpe: {oos_sharpe:.2f}",
    )

    # ── 4. Profit factor ──────────────────────────────────────────────────────
    pf      = full_metrics.get("profit_factor", 0.0)
    req_pf  = cfg["min_profit_factor"]
    _hard(
        "min_profit_factor", pf < req_pf,
        round(pf, 4), req_pf, round(pf - req_pf, 4),
        f"Profit factor too low: {pf:.2f} < {req_pf:.1f}",
        f"Solid profit factor: {pf:.2f}",
    )

    # ── 5. OOS return ─────────────────────────────────────────────────────────
    req_oos_ret = cfg["min_oos_return"]
    if oos is not None:
        _hard(
            "oos_return", oos.total_return <= req_oos_ret,
            round(oos.total_return, 4), req_oos_ret, round(oos.total_return - req_oos_ret, 4),
            f"Negative OOS return: {oos.total_return:.1%}",
            f"Positive OOS return: {oos.total_return:.1%}",
        )
    else:
        diagnostics.append(FilterRuleResult(
            rule_name="oos_return", actual_value=None, required_value=req_oos_ret,
            margin_to_pass=-1.0, passed=False, severity="critical", is_warning=False,
        ))
        rejections.append("No out-of-sample period data available")

    # ── 6. Multi-stock requirement ────────────────────────────────────────────
    req_stocks = cfg["min_stocks"]
    _hard(
        "min_stocks", n_stocks_tested < req_stocks,
        float(n_stocks_tested), float(req_stocks), float(n_stocks_tested - req_stocks),
        f"Works on only {n_stocks_tested} stock(s); need ≥{req_stocks}",
        f"Generalises across {n_stocks_tested} stocks",
    )

    # ── 7. Recent 3-month performance ─────────────────────────────────────────
    req_3m = cfg["max_recent_3m_loss"]
    _hard(
        "recent_3m", recent_3m_return < req_3m,
        round(recent_3m_return, 4), req_3m, round(recent_3m_return - req_3m, 4),
        f"Recent 3M strongly negative: {recent_3m_return:.1%}",
        f"Recent 3M acceptable: {recent_3m_return:.1%}",
    )

    # ── 8. OOS Sharpe stability vs training ───────────────────────────────────
    req_ratio = cfg.get("oos_sharpe_stability_ratio", 0.5)
    if train and oos and train.sharpe > 0.1:
        ratio  = oos.sharpe / train.sharpe
        margin = round(ratio - req_ratio, 4)
        _hard(
            "oos_sharpe_stability", ratio < req_ratio,
            round(ratio, 4), req_ratio, margin,
            f"OOS Sharpe collapsed vs training: "
            f"{oos.sharpe:.2f} vs {train.sharpe:.2f} ({ratio:.0%} ratio)",
            f"Sharpe stable across periods: train={train.sharpe:.2f}, oos={oos.sharpe:.2f}",
        )

    # ── 9. Optional hard fail: require positive full-period Sharpe ────────────
    if cfg.get("require_positive_full_period_sharpe", False):
        _hard(
            "require_positive_full_period_sharpe", full_sharpe <= 0.0,
            round(full_sharpe, 4), 0.0, round(full_sharpe, 4),
            f"Full-period Sharpe non-positive: {full_sharpe:.2f}",
            f"Full-period Sharpe positive: {full_sharpe:.2f}",
        )

    # ── 10. Optional hard fail: require positive train Sharpe ─────────────────
    if cfg.get("require_positive_train_sharpe", False):
        _hard(
            "require_positive_train_sharpe", train_sharpe <= 0.0,
            round(train_sharpe, 4), 0.0, round(train_sharpe, 4),
            f"Train Sharpe non-positive: {train_sharpe:.2f}",
            f"Train Sharpe positive: {train_sharpe:.2f}",
        )

    # ═══════════════════════════ WARNING RULES ════════════════════════════════
    # These never cause FAILED_FILTER; they produce PASSED_WITH_WARNINGS instead.

    # ── W1. Full-period Sharpe warning ────────────────────────────────────────
    req_fp_warn = cfg.get("min_full_period_sharpe_warning", 0.0)
    _warn(
        "min_full_period_sharpe_warning",
        full_sharpe < req_fp_warn,
        round(full_sharpe, 4), req_fp_warn, round(full_sharpe - req_fp_warn, 4),
        f"Full-period Sharpe is weak ({full_sharpe:.2f}); strategy may have "
        f"underperformed during the training window",
        f"Full-period Sharpe acceptable: {full_sharpe:.2f}",
    )

    # ── W2. Train Sharpe warning ──────────────────────────────────────────────
    req_tr_warn = cfg.get("min_train_sharpe_warning", 0.0)
    _warn(
        "min_train_sharpe_warning",
        train_sharpe < req_tr_warn,
        round(train_sharpe, 4), req_tr_warn, round(train_sharpe - req_tr_warn, 4),
        f"Train Sharpe is weak ({train_sharpe:.2f}); performance may be "
        f"concentrated in the OOS window",
        f"Train Sharpe acceptable: {train_sharpe:.2f}",
    )

    # ── W3. Regime-sensitivity warning ────────────────────────────────────────
    # Fires when OOS is strong (≥ min_oos_sharpe) but train is weak (< 0.3).
    # Indicates the strategy may only work in the recent market regime.
    regime_threshold = 0.3
    regime_triggered = (
        oos_sharpe >= req_oos_sh
        and train_sharpe < regime_threshold
    )
    _warn(
        "regime_sensitivity",
        regime_triggered,
        round(train_sharpe, 4), regime_threshold,
        round(train_sharpe - regime_threshold, 4),
        f"Regime sensitivity: OOS Sharpe={oos_sharpe:.2f} is strong but "
        f"train Sharpe={train_sharpe:.2f} is weak — strategy may only work "
        f"in the recent market regime",
        f"No regime-sensitivity concern detected",
    )

    has_hard_failures = bool(rejections)   # any hard rule produced a rejection message

    return FilterResult(
        passed=not has_hard_failures,
        rejection_reasons=rejections,
        pass_reasons=passes,
        filter_diagnostics=diagnostics,
        warning_reasons=warn_msgs,
    )
