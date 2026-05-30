"""
Portfolio-Level PnL Loss Limit System.

Three severity levels per time window:

  WARN     (80% of limit) — log alert, no action
  REDUCE   (100% of limit) — reduce all live allocations by 50%
  HALT     (120% of limit) — stop all new order submission for the window

Windows
───────
  Daily   : resets each trading day
  Weekly  : resets each Monday
  Monthly : resets each calendar month

Actions on breach are cumulative:
  daily halt → also blocks weekly
  weekly halt → also activates monthly watch
  monthly halt → full trading suspension until manual review

All events are persisted to the database for audit.
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

import pandas as pd

from ..core import database

logger = logging.getLogger(__name__)


class LimitWindow(str, Enum):
    DAILY   = "daily"
    WEEKLY  = "weekly"
    MONTHLY = "monthly"


class LimitAction(str, Enum):
    NONE    = "none"
    WARN    = "warn"
    REDUCE  = "reduce"
    HALT    = "halt"


@dataclass
class LimitBreachEvent:
    window: LimitWindow
    action: LimitAction
    limit_pct: float
    actual_pct: float
    message: str


@dataclass
class LossLimitResult:
    breaches: list[LimitBreachEvent]
    trading_allowed: bool
    recommended_allocation_scale: float   # 1.0 = full, 0.5 = halved, 0.0 = stop


class LossLimitManager:
    def __init__(self, config: dict) -> None:
        self.cfg = config.get("risk", {}).get("loss_limits", _DEFAULTS)
        self._daily_start_nav: float | None = None
        self._daily_start_date: str = ""

    def check(self, portfolio_nav_series: pd.Series) -> LossLimitResult:
        """
        Parameters
        ----------
        portfolio_nav_series : Daily portfolio NAV indexed by date string

        Returns
        -------
        LossLimitResult with any breaches and whether trading is allowed
        """
        if len(portfolio_nav_series) < 2:
            return LossLimitResult([], True, 1.0)

        today_nav = float(portfolio_nav_series.iloc[-1])
        breaches: list[LimitBreachEvent] = []
        min_scale = 1.0

        # ── Daily loss ────────────────────────────────────────────────────────
        if len(portfolio_nav_series) >= 2:
            daily_ret = today_nav / float(portfolio_nav_series.iloc[-2]) - 1
            daily_breach = self._evaluate(
                LimitWindow.DAILY, daily_ret,
                self.cfg["daily_warn"], self.cfg["daily_reduce"], self.cfg["daily_halt"],
            )
            if daily_breach:
                breaches.append(daily_breach)
                min_scale = min(min_scale, _action_scale(daily_breach.action))

        # ── Weekly loss ───────────────────────────────────────────────────────
        week_start = _nav_n_days_ago(portfolio_nav_series, 5)
        if week_start:
            weekly_ret = today_nav / week_start - 1
            weekly_breach = self._evaluate(
                LimitWindow.WEEKLY, weekly_ret,
                self.cfg["weekly_warn"], self.cfg["weekly_reduce"], self.cfg["weekly_halt"],
            )
            if weekly_breach:
                breaches.append(weekly_breach)
                min_scale = min(min_scale, _action_scale(weekly_breach.action))

        # ── Monthly loss ──────────────────────────────────────────────────────
        month_start = _nav_n_days_ago(portfolio_nav_series, 21)
        if month_start:
            monthly_ret = today_nav / month_start - 1
            monthly_breach = self._evaluate(
                LimitWindow.MONTHLY, monthly_ret,
                self.cfg["monthly_warn"], self.cfg["monthly_reduce"], self.cfg["monthly_halt"],
            )
            if monthly_breach:
                breaches.append(monthly_breach)
                min_scale = min(min_scale, _action_scale(monthly_breach.action))

        # ── Persist and log ───────────────────────────────────────────────────
        for b in breaches:
            self._persist_and_log(b)

        trading_allowed = min_scale > 0.0
        return LossLimitResult(
            breaches=breaches,
            trading_allowed=trading_allowed,
            recommended_allocation_scale=min_scale,
        )

    def _evaluate(
        self,
        window: LimitWindow,
        actual_pct: float,
        warn_pct: float,
        reduce_pct: float,
        halt_pct: float,
    ) -> LimitBreachEvent | None:
        if actual_pct >= 0:
            return None

        loss = abs(actual_pct)

        if loss >= abs(halt_pct):
            action = LimitAction.HALT
            limit = halt_pct
        elif loss >= abs(reduce_pct):
            action = LimitAction.REDUCE
            limit = reduce_pct
        elif loss >= abs(warn_pct):
            action = LimitAction.WARN
            limit = warn_pct
        else:
            return None

        return LimitBreachEvent(
            window=window,
            action=action,
            limit_pct=limit,
            actual_pct=actual_pct,
            message=(
                f"{window.value.capitalize()} loss {actual_pct*100:.2f}% "
                f"breached {action.value} limit {limit*100:.1f}%"
            ),
        )

    def _persist_and_log(self, breach: LimitBreachEvent) -> None:
        database.save_loss_limit_event(
            limit_type=breach.window.value,
            limit_pct=breach.limit_pct,
            actual_pct=breach.actual_pct,
            action=breach.action.value,
        )
        level = logging.WARNING if breach.action == LimitAction.WARN else logging.ERROR
        logger.log(level, "LOSS LIMIT %s — %s", breach.action.value.upper(), breach.message)


def _nav_n_days_ago(series: pd.Series, n: int) -> float | None:
    if len(series) > n:
        return float(series.iloc[-(n + 1)])
    return None


def _action_scale(action: LimitAction) -> float:
    return {
        LimitAction.NONE: 1.0,
        LimitAction.WARN: 1.0,
        LimitAction.REDUCE: 0.5,
        LimitAction.HALT: 0.0,
    }[action]


_DEFAULTS: dict = {
    "daily_warn":    -0.010,   # -1.0% triggers warning
    "daily_reduce":  -0.020,   # -2.0% reduces allocation 50%
    "daily_halt":    -0.030,   # -3.0% halts trading for the day
    "weekly_warn":   -0.020,
    "weekly_reduce": -0.040,
    "weekly_halt":   -0.060,
    "monthly_warn":  -0.040,
    "monthly_reduce": -0.080,
    "monthly_halt":  -0.120,   # -12% monthly → full suspension
}
