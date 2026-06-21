"""
Dynamic Position Sizing Engine.

Given a signal and current portfolio state, computes how many
shares/units to trade — respecting risk limits and regime.

Supported models
────────────────
  fixed_fractional      : fixed % of portfolio per trade
  volatility_targeting  : scale to reach target portfolio volatility
  risk_budget           : max $ risk / expected move per share
  kelly                 : fractional Kelly criterion (capped)
  confidence_weighted   : base size × signal confidence score
  drawdown_adaptive     : reduce size in proportion to current drawdown
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from enum import StrEnum

logger = logging.getLogger(__name__)

_DEFAULT_RISK_FREE = 0.05
_TRADING_DAYS      = 252


class SizingModel(StrEnum):
    FIXED_FRACTIONAL   = "fixed_fractional"
    VOLATILITY_TARGET  = "volatility_target"
    RISK_BUDGET        = "risk_budget"
    KELLY              = "kelly"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    DRAWDOWN_ADAPTIVE  = "drawdown_adaptive"


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class SizingConfig:
    model: SizingModel = SizingModel.VOLATILITY_TARGET

    # Fixed fractional
    fixed_fraction: float = 0.02            # 2% of capital per trade

    # Volatility targeting
    target_volatility: float = 0.15        # 15% annualised portfolio vol
    vol_lookback_days: int = 20

    # Risk budget
    max_loss_per_trade: float = 500.0      # max $ loss per trade
    stop_loss_pct: float = 0.02            # expected move used as stop

    # Kelly
    kelly_fraction: float = 0.25           # fractional Kelly (25% = quarter-Kelly)
    kelly_cap: float = 0.10                # max Kelly-sized position as % of capital

    # Confidence scaling
    confidence_scale_min: float = 0.50    # at confidence=0, use 50% of base size
    confidence_scale_max: float = 1.50    # at confidence=1, use 150% of base size

    # Drawdown adaptive
    drawdown_threshold: float = 0.10      # at 10% drawdown start reducing
    drawdown_full_stop: float = 0.25      # at 25% drawdown, size = 0

    # Risk limits (hard caps applied to ALL models)
    max_position_pct: float = 0.20        # max 20% of capital in one position
    max_strategy_exposure_pct: float = 0.30
    max_portfolio_risk_pct: float = 0.05  # max 5% VaR-equivalent risk/day
    max_drawdown_limit_pct: float = 0.20  # kill all new positions above this


# ── Context ───────────────────────────────────────────────────────────────────

@dataclass
class SizingContext:
    """Snapshot of current portfolio state needed for sizing calculations."""
    capital: float
    current_drawdown: float       # fraction, e.g. 0.08 = 8% drawdown
    current_exposure: float       # total long+short / capital
    strategy_exposure: float      # this strategy's notional / capital
    daily_vol: float              # daily % vol of the instrument
    annual_vol: float             # annualised vol
    expected_return: float        # expected annualised return
    signal_confidence: float      # 0–1 quality score
    regime_suitability: float     # 0–1 regime-adjusted confidence
    liquidity_score: float = 1.0  # 0–1 (1 = no liquidity constraint)


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class SizingResult:
    model: SizingModel
    shares: float                 # computed position size in units
    notional: float               # shares × price
    position_pct: float           # notional / capital
    risk_dollars: float           # estimated max loss
    capped: bool = False          # True if risk limit hit
    cap_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "model": self.model.value,
            "shares": round(self.shares, 2),
            "notional": round(self.notional, 2),
            "position_pct": round(self.position_pct, 4),
            "risk_dollars": round(self.risk_dollars, 2),
            "capped": self.capped,
            "cap_reason": self.cap_reason,
        }


# ── Engine ────────────────────────────────────────────────────────────────────

class PositionSizer:
    """
    Computes trade size for a given instrument/strategy signal.

    Usage
    ─────
    sizer = PositionSizer(config)
    result = sizer.size(price=150.0, context=ctx)
    """

    def __init__(self, config: SizingConfig | dict | None = None) -> None:
        if isinstance(config, dict):
            valid = {f for f in SizingConfig.__dataclass_fields__}
            self.cfg = SizingConfig(**{k: v for k, v in config.items() if k in valid})
        elif config is None:
            self.cfg = SizingConfig()
        else:
            self.cfg = config

    def size(self, price: float, context: SizingContext) -> SizingResult:
        """Compute position size in shares, then apply all risk caps."""
        cfg = self.cfg
        if price <= 0 or context.capital <= 0:
            return self._zero(price, context)

        # Hard kill: drawdown too large
        if context.current_drawdown >= cfg.max_drawdown_limit_pct:
            return self._zero(price, context, capped=True,
                              reason=f"Drawdown {context.current_drawdown:.1%} ≥ limit {cfg.max_drawdown_limit_pct:.1%}")

        # Compute uncapped notional
        notional = self._compute_notional(price, context)

        # Cap by max position size
        max_notional = cfg.max_position_pct * context.capital
        capped, reason = False, ""
        if notional > max_notional:
            notional = max_notional
            capped, reason = True, f"Capped at max_position_pct={cfg.max_position_pct:.0%}"

        # Cap by strategy exposure
        max_strat = cfg.max_strategy_exposure_pct * context.capital
        existing_strat = context.strategy_exposure * context.capital
        if existing_strat + notional > max_strat:
            notional = max(0, max_strat - existing_strat)
            capped, reason = True, f"Capped at max_strategy_exposure={cfg.max_strategy_exposure_pct:.0%}"

        # Liquidity cap
        if context.liquidity_score < 1.0:
            notional *= context.liquidity_score
            if context.liquidity_score < 0.5:
                capped, reason = True, f"Liquidity constraint: {context.liquidity_score:.2f}"

        shares = notional / price
        risk_dollars = notional * context.daily_vol * 2.33  # 99% VaR proxy

        return SizingResult(
            model=cfg.model,
            shares=round(shares, 4),
            notional=round(notional, 2),
            position_pct=round(notional / context.capital, 4),
            risk_dollars=round(risk_dollars, 2),
            capped=capped,
            cap_reason=reason,
        )

    def _compute_notional(self, price: float, ctx: SizingContext) -> float:
        cfg = self.cfg
        C = ctx.capital
        model = cfg.model

        if model == SizingModel.FIXED_FRACTIONAL:
            return C * cfg.fixed_fraction

        elif model == SizingModel.VOLATILITY_TARGET:
            # Scale so that contribution to portfolio vol = target_vol / n_strategies
            target = cfg.target_volatility
            daily_vol = max(ctx.daily_vol, 1e-4)
            return (target * C) / (daily_vol * math.sqrt(_TRADING_DAYS))

        elif model == SizingModel.RISK_BUDGET:
            # Size so max loss (stop) = max_loss_per_trade
            stop_pct = max(cfg.stop_loss_pct, 0.001)
            return cfg.max_loss_per_trade / stop_pct

        elif model == SizingModel.KELLY:
            # Kelly: f* = (μ - rf) / σ²   (annualised)
            mu = max(ctx.expected_return - _DEFAULT_RISK_FREE, 0)
            vol2 = max(ctx.annual_vol ** 2, 1e-6)
            kelly_frac = min(mu / vol2 * cfg.kelly_fraction, cfg.kelly_cap)
            return C * kelly_frac

        elif model == SizingModel.CONFIDENCE_WEIGHTED:
            base = C * cfg.fixed_fraction
            scale = (
                cfg.confidence_scale_min
                + (cfg.confidence_scale_max - cfg.confidence_scale_min)
                * ctx.signal_confidence * ctx.regime_suitability
            )
            return base * scale

        elif model == SizingModel.DRAWDOWN_ADAPTIVE:
            base = C * cfg.fixed_fraction
            dd = ctx.current_drawdown
            if dd <= cfg.drawdown_threshold:
                scale = 1.0
            elif dd >= cfg.drawdown_full_stop:
                scale = 0.0
            else:
                # Linear ramp-down between threshold and full_stop
                scale = 1.0 - (dd - cfg.drawdown_threshold) / (
                    cfg.drawdown_full_stop - cfg.drawdown_threshold
                )
            return base * max(0, scale)

        return C * cfg.fixed_fraction

    def _zero(
        self, price: float, ctx: SizingContext,
        capped: bool = False, reason: str = ""
    ) -> SizingResult:
        return SizingResult(
            model=self.cfg.model, shares=0, notional=0,
            position_pct=0, risk_dollars=0,
            capped=capped, cap_reason=reason,
        )
