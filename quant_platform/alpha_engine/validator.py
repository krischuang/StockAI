"""
Alpha safety validator.

Checks formula and backtest results for common issues:
  - Excessive NaN values
  - Constant signals (zero variance)
  - Extreme Sharpe (likely overfitting)
  - Extreme turnover
  - Too few effective observations
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .formula import Node


def validate_alpha_df(
    alpha_df: pd.DataFrame,
    max_nan_ratio: float = 0.40,
    min_symbols: int = 5,
) -> tuple[bool, str]:
    """
    Validate the alpha score DataFrame before backtesting.

    Returns (is_valid, rejection_reason).
    """
    if alpha_df.empty:
        return False, "Empty alpha DataFrame"

    # 1. NaN ratio
    nan_ratio = float(alpha_df.isna().sum().sum()) / max(1, alpha_df.size)
    if nan_ratio > max_nan_ratio:
        return False, f"Too many NaN values: {nan_ratio:.1%} (limit {max_nan_ratio:.0%})"

    # 2. Drop all-NaN rows to get effective dates
    effective = alpha_df.dropna(how="all")
    if len(effective) < 30:
        return False, f"Only {len(effective)} effective dates after warmup"

    # 3. Enough symbols with data
    valid_symbols = int((effective.notna().sum(axis=0) >= 20).sum())
    if valid_symbols < min_symbols:
        return False, f"Only {valid_symbols} symbols with sufficient data"

    # 4. Signal variance — reject constant alpha
    cross_var = effective.var(axis=1).mean()
    if float(cross_var) < 1e-10:
        return False, "Alpha has near-zero cross-sectional variance (constant signal)"

    return True, ""


def validate_backtest(metrics: dict) -> tuple[bool, list[str]]:
    """
    Validate backtest metrics.  Returns (is_acceptable, warning_labels).

    is_acceptable = False → reject (hard failure)
    warnings = list of soft labels to show in UI
    """
    warnings: list[str] = []

    sharpe = metrics.get("sharpe_ratio", 0.0) or 0.0
    max_dd = metrics.get("max_drawdown_pct", -100.0) or -100.0
    n_days = metrics.get("n_days", 0) or 0
    n_reb = metrics.get("n_rebalances", 0) or 0
    annual_to = metrics.get("annual_turnover", 0.0) or 0.0
    stability = metrics.get("stability_score", 0.0) or 0.0
    win_rate = metrics.get("win_rate", 0.0) or 0.0

    # Hard rejections
    if n_days < 50:
        return False, ["Low trade count"]
    if n_reb < 5:
        return False, ["Too few rebalances"]
    if sharpe > 8.0:
        warnings.append("Overfitting risk")  # suspiciously high
    if sharpe < -1.0:
        return False, ["Very poor performance"]

    # Soft warnings
    if sharpe > 4.0:
        warnings.append("Overfitting risk")
    if abs(max_dd) > 40:
        warnings.append("High drawdown")
    if annual_to > 10.0:
        warnings.append("High turnover")
    if n_reb < 10:
        warnings.append("Low trade count")
    if stability < 0.5:
        warnings.append("Poor recent performance")
    if stability < 0.4:
        warnings.append("Unstable by regime")
    if win_rate < 0.4:
        warnings.append("Low win rate")

    return True, warnings


def is_duplicate(formula_str: str, existing: list[str]) -> bool:
    return formula_str in existing


def check_formula_complexity(node: Node, max_depth: int = 6, max_ops: int = 10) -> tuple[bool, str]:
    if node.depth() > max_depth:
        return False, f"Formula depth {node.depth()} exceeds limit {max_depth}"
    if node.operator_count() > max_ops:
        return False, f"Operator count {node.operator_count()} exceeds limit {max_ops}"
    return True, ""
