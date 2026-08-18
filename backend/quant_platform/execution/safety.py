"""
Trading Safety Guardrails.

All LIVE orders pass through this layer before reaching a broker.
Any rule failure → order rejected, event logged, no execution.

The global kill switch overrides every strategy regardless of rule state.

Rules (all configurable)
────────────────────────
  max_daily_loss          : reject if today's realised loss > limit
  max_drawdown            : reject if account drawdown > limit
  max_position_size_pct   : reject if resulting position > % of equity
  max_order_size_pct      : reject if single order > % of equity
  max_open_positions      : reject if already at position limit
  max_trades_per_day      : reject if daily trade count at limit
  max_leverage            : reject if resulting gross exposure > limit × equity
  allowed_symbols         : if non-empty, only these symbols may trade
  blocked_symbols         : always reject orders for these symbols
  market_hours_check      : reject orders outside configured window (UTC)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Any

from ..core import database
from ..core.timeutils import now_syd_iso
from .modes import TradingMode

logger = logging.getLogger(__name__)

# ── Kill switch (in-memory singleton, persisted to DB on change) ──────────────

_KILL_SWITCH_ENABLED: bool = False      # True = all orders blocked in ALL modes


def enable_kill_switch(reason: str = "", by: str = "system") -> None:
    global _KILL_SWITCH_ENABLED
    _KILL_SWITCH_ENABLED = True
    database.set_kill_switch(enabled=True, reason=reason, changed_by=by)
    logger.critical("KILL SWITCH ENABLED — all orders blocked in all modes. Reason: %s", reason)


def disable_kill_switch(by: str = "system") -> None:
    global _KILL_SWITCH_ENABLED
    _KILL_SWITCH_ENABLED = False
    database.set_kill_switch(enabled=False, reason="", changed_by=by)
    logger.info("Kill switch disabled by %s", by)


def kill_switch_active() -> bool:
    return _KILL_SWITCH_ENABLED


def load_kill_switch_from_db() -> None:
    """Restore kill switch state from the database on API startup."""
    global _KILL_SWITCH_ENABLED
    try:
        state = database.get_kill_switch_state()
        _KILL_SWITCH_ENABLED = bool(state.get("enabled", 0))
        if _KILL_SWITCH_ENABLED:
            logger.critical(
                "Kill switch restored from DB — all orders blocked. Reason: %s",
                state.get("reason", ""),
            )
        else:
            logger.info("Kill switch state loaded from DB: disabled")
    except Exception as exc:
        logger.warning("Could not load kill switch state from DB: %s", exc)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class SafetyConfig:
    # Loss limits
    max_daily_loss_pct: float = 0.03        # 3% of equity
    max_drawdown_pct: float = 0.15          # 15% from peak

    # Position & order sizing
    max_position_size_pct: float = 0.20     # 20% per symbol
    max_order_size_pct: float = 0.10        # 10% per single order
    max_open_positions: int = 20
    max_trades_per_day: int = 100
    max_leverage: float = 1.0               # 1.0 = no leverage

    # Symbol filters
    allowed_symbols: list[str] = field(default_factory=list)   # empty = all allowed
    blocked_symbols: list[str] = field(default_factory=list)

    # Turnover — order-level defense in depth; the primary enforcement is
    # portfolio-wide (portfolio_risk/risk_limits.py's max_daily_turnover_pct,
    # checked pre-order-generation). This catches the same failure mode one
    # layer closer to the broker call.
    max_turnover_pct: float | None = None   # None = unenforced at this layer

    # Market hours (UTC)
    market_hours_check: bool = True
    market_open_utc: str = "13:30"          # NYSE open
    market_close_utc: str = "20:00"         # NYSE close
    market_hours_hard_block: bool = False   # False = warning only (dev/paper default); True = reject

    # Mode enforcement — which trading modes get safety checks applied.
    # Default: all modes (PAPER, SHADOW, LIVE) so safety is never bypassed in dev/test.
    enforce_for_modes: list[TradingMode] = field(
        default_factory=lambda: [TradingMode.PAPER, TradingMode.SHADOW, TradingMode.LIVE]
    )

    @classmethod
    def from_dict(cls, d: dict) -> "SafetyConfig":
        valid = {k for k in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in valid}
        if "enforce_for_modes" in filtered and isinstance(filtered["enforce_for_modes"], list):
            filtered["enforce_for_modes"] = [TradingMode(m) for m in filtered["enforce_for_modes"]]
        return cls(**filtered)


# ── Live trading preparation — scaffolding only ───────────────────────────────
#
# Live execution is not implemented. IBKRLiveBrokerAdapter._broker() (see
# execution/adapters.py) raises NotImplementedError unconditionally and is
# never instantiated by any pipeline step — a structural block, not a flag
# that could be flipped by mistake. Nothing in the codebase reads
# LIVE_TRADING_ENABLED, LIVE_TRADING_CAPITAL_CAP, or LIVE_RISK_LIMITS today;
# they exist so that whenever a real live-account broker is implemented, the
# tighter risk posture and explicit opt-in are already designed rather than
# retrofitted under pressure. Reaching strategy_candidates.status ==
# LIVE_READY (see autonomous/orchestrator.py::_step_live_readiness_evaluation)
# never places a real order on its own — it requires this env flag AND a
# concrete live broker implementation AND OPERATOR_SIGN_OFF, none of which
# exist yet.

LIVE_TRADING_ENABLED_ENV_VAR = "LIVE_TRADING_ENABLED"  # unset/false today; always fails closed
LIVE_TRADING_CAPITAL_CAP_USD = 500.0  # tiny cap for the first live deployment, once one exists

# Deliberately tighter than SafetyConfig()'s paper-mode defaults — live
# capital should be materially more conservative than paper until a real
# track record justifies loosening it.
LIVE_RISK_LIMITS = SafetyConfig(
    max_daily_loss_pct=0.01,
    max_drawdown_pct=0.05,
    max_position_size_pct=0.05,
    max_order_size_pct=0.03,
    max_open_positions=5,
    max_trades_per_day=10,
    max_leverage=1.0,
    max_turnover_pct=0.25,
    market_hours_check=True,
    market_hours_hard_block=True,
    enforce_for_modes=[TradingMode.LIVE],
)


@dataclass
class OrderContext:
    """Snapshot of account state at order submission time."""
    equity: float
    cash: float
    open_positions: dict[str, float]    # symbol → market_value
    daily_realised_pnl: float
    peak_equity: float
    trades_today: int
    mode: TradingMode
    traded_notional_today: float = 0.0


@dataclass
class SafetyResult:
    approved: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def rejection_reason(self) -> str:
        return "; ".join(self.violations) if self.violations else ""


# ── Guardrails engine ─────────────────────────────────────────────────────────

class SafetyGuardrails:
    """
    Validates an order against all configured safety rules.

    Usage
    -----
    guardrails = SafetyGuardrails(config)
    result = guardrails.validate(symbol, side, quantity, price, context)
    if not result.approved:
        # log and reject
    """

    def __init__(self, config: SafetyConfig | dict | None = None) -> None:
        if isinstance(config, dict):
            self.cfg = SafetyConfig.from_dict(config)
        elif config is None:
            self.cfg = SafetyConfig()
        else:
            self.cfg = config

    # ── Public API ─────────────────────────────────────────────────────────────

    def validate(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        context: OrderContext,
        strategy_id: str = "",
    ) -> SafetyResult:
        """
        Run all safety checks. Returns SafetyResult.
        Rejected orders are persisted to the violations log for all enforced modes.
        """
        violations: list[str] = []
        warnings: list[str] = []

        # 0. Kill switch — blocks ALL modes regardless of enforce_for_modes config
        if _KILL_SWITCH_ENABLED:
            violations.append("Global kill switch is active — all orders blocked")
            self._log_violation(symbol, side, quantity, price, violations, strategy_id, context.mode)
            return SafetyResult(approved=False, violations=violations)

        # Only apply guardrails to modes that are explicitly configured for enforcement.
        # Default: LIVE only.  Paper/Shadow can be added via SafetyConfig.enforce_for_modes.
        if context.mode not in self.cfg.enforce_for_modes:
            return SafetyResult(approved=True)

        order_value = price * quantity

        # 1. Blocked symbols
        if symbol in self.cfg.blocked_symbols:
            violations.append(f"Symbol {symbol} is on the blocked list")

        # 2. Allowed symbols filter
        if self.cfg.allowed_symbols and symbol not in self.cfg.allowed_symbols:
            violations.append(f"Symbol {symbol} is not in the allowed list")

        # 3. Max order size
        if context.equity > 0:
            order_pct = order_value / context.equity
            if order_pct > self.cfg.max_order_size_pct:
                violations.append(
                    f"Order size {order_pct:.1%} exceeds max {self.cfg.max_order_size_pct:.1%} of equity"
                )

        # 4. Max position size (post-fill)
        if side == "buy" and context.equity > 0:
            current_pos_value = context.open_positions.get(symbol, 0.0)
            new_pos_value = current_pos_value + order_value
            pos_pct = new_pos_value / context.equity
            if pos_pct > self.cfg.max_position_size_pct:
                violations.append(
                    f"Resulting position {pos_pct:.1%} exceeds max {self.cfg.max_position_size_pct:.1%}"
                )

        # 5. Max open positions
        n_positions = len(context.open_positions)
        if side == "buy" and symbol not in context.open_positions:
            if n_positions >= self.cfg.max_open_positions:
                violations.append(
                    f"Open positions {n_positions} at limit {self.cfg.max_open_positions}"
                )

        # 6. Max trades per day
        if context.trades_today >= self.cfg.max_trades_per_day:
            violations.append(
                f"Daily trade count {context.trades_today} at limit {self.cfg.max_trades_per_day}"
            )

        # 7. Daily loss limit
        if context.equity > 0:
            daily_loss_pct = -context.daily_realised_pnl / context.equity
            if daily_loss_pct > self.cfg.max_daily_loss_pct:
                violations.append(
                    f"Daily loss {daily_loss_pct:.1%} exceeds limit {self.cfg.max_daily_loss_pct:.1%}"
                )

        # 8. Drawdown limit
        if context.peak_equity > 0 and context.equity > 0:
            drawdown = 1.0 - context.equity / context.peak_equity
            if drawdown > self.cfg.max_drawdown_pct:
                violations.append(
                    f"Account drawdown {drawdown:.1%} exceeds limit {self.cfg.max_drawdown_pct:.1%}"
                )

        # 9. Leverage
        total_long = sum(v for v in context.open_positions.values()) + (
            order_value if side == "buy" else 0.0
        )
        if context.equity > 0 and total_long / context.equity > self.cfg.max_leverage:
            violations.append(
                f"Gross exposure {total_long/context.equity:.2f}× exceeds leverage limit {self.cfg.max_leverage:.1f}×"
            )

        # 10. Market hours
        if self.cfg.market_hours_check:
            now_utc = datetime.utcnow().time()
            open_t = _parse_time(self.cfg.market_open_utc)
            close_t = _parse_time(self.cfg.market_close_utc)
            if not (open_t <= now_utc <= close_t):
                msg = f"Order submitted outside market hours {self.cfg.market_open_utc}–{self.cfg.market_close_utc} UTC"
                if self.cfg.market_hours_hard_block:
                    violations.append(msg)
                else:
                    warnings.append(msg)

        # 11. Turnover — order-level defense in depth (portfolio-wide cap is
        # the primary enforcement, in portfolio_risk/risk_limits.py)
        if self.cfg.max_turnover_pct is not None and context.equity > 0:
            turnover_pct = (context.traded_notional_today + order_value) / context.equity
            if turnover_pct > self.cfg.max_turnover_pct:
                violations.append(
                    f"Daily turnover {turnover_pct:.1%} would exceed max {self.cfg.max_turnover_pct:.1%} of equity"
                )

        approved = len(violations) == 0
        if violations:
            self._log_violation(symbol, side, quantity, price, violations, strategy_id, context.mode)

        return SafetyResult(approved=approved, violations=violations, warnings=warnings)

    # ── Internal ───────────────────────────────────────────────────────────────

    def _log_violation(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        violations: list[str],
        strategy_id: str,
        mode: TradingMode,
    ) -> None:
        database.save_safety_violation({
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "order_value": price * quantity,
            "strategy_id": strategy_id,
            "mode": mode.value,
            "violations": violations,
            "rejected_at": now_syd_iso(),
        })
        logger.warning(
            "Safety violation [%s %s %g @ %.2f]: %s",
            side.upper(), symbol, quantity, price, "; ".join(violations),
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_time(t_str: str) -> time:
    h, m = t_str.split(":")
    return time(int(h), int(m))
