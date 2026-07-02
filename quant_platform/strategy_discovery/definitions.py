"""Strategy discovery data models, enums, and shared constants."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class StrategyStatus(str, Enum):
    GENERATED               = "GENERATED"
    BACKTESTING             = "BACKTESTING"
    FAILED_FILTER           = "FAILED_FILTER"
    PASSED_BACKTEST         = "PASSED_BACKTEST"
    PASSED_WITH_WARNINGS    = "PASSED_WITH_WARNINGS"
    PAPER_TRADING_CANDIDATE = "PAPER_TRADING_CANDIDATE"
    PAPER_TRADING           = "PAPER_TRADING"
    # IBKR paper-account trading (Phase 4.8) — sits between internal paper/shadow
    # and LIVE_READY. See autonomous/orchestrator.py module docstring for the
    # full status-mapping rationale (no new AutonomousLifecycleManager state).
    IB_PAPER_ELIGIBLE       = "IB_PAPER_ELIGIBLE"   # passed ibkr_paper_eligibility_check
    IB_PAPER_ACTIVE         = "IB_PAPER_ACTIVE"     # passed ibkr_paper_performance_gate
    IB_PAPER_DEGRADED       = "IB_PAPER_DEGRADED"   # ibkr metrics degraded
    IB_PAPER_PAUSED         = "IB_PAPER_PAUSED"     # reconciliation failed / repeated order errors
    LIVE_READY              = "LIVE_READY"


class FactorType(str, Enum):
    RSI = "RSI"
    MOVING_AVERAGE = "MOVING_AVERAGE"
    MOMENTUM = "MOMENTUM"
    VOLATILITY = "VOLATILITY"
    ATR = "ATR"
    VOLUME = "VOLUME"
    BREAKOUT = "BREAKOUT"
    MEAN_REVERSION = "MEAN_REVERSION"
    TREND_FOLLOWING = "TREND_FOLLOWING"


UNIVERSES: dict[str, list[str]] = {
    "NASDAQ20": [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "COST", "NFLX",
        "AMD", "QCOM", "AMAT", "INTC", "MU", "LRCX", "KLAC", "MRVL", "ADI", "ON",
    ],
    "FAANG": ["META", "AAPL", "AMZN", "NFLX", "GOOGL"],
    "SP500_LARGE": [
        "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "JPM", "V", "XOM", "UNH",
        "MA", "JNJ", "HD", "PG", "MRK", "COST", "ABBV", "CVX", "BAC", "KO",
        "WMT", "PEP", "ORCL", "CSCO", "TMO", "DIS", "ADBE", "ACN", "LLY", "AVGO",
    ],
    "ETF_DIVERSIFIED": [
        "SPY", "QQQ", "IWM", "EFA", "EEM", "GLD", "TLT", "VNQ",
        "XLF", "XLE", "XLK", "XLV", "XLI", "XLP", "XLU",
    ],
}

# [start, end) date ranges for each validation period
PERIODS: dict[str, tuple[str, str]] = {
    "train":      ("2020-01-01", "2023-12-31"),
    "validation": ("2024-01-01", "2024-12-31"),
    "oos":        ("2025-01-01", "2026-06-20"),
}

# Extra lookback buffer so 200-day MAs are warm by the time train starts
DATA_START = "2019-01-01"
DATA_END   = "2026-06-20"


@dataclass
class RiskRules:
    stopLossATR:  float = 2.0
    takeProfitATR: float = 3.0
    maxHoldDays:  int   = 20

    def to_dict(self) -> dict:
        return {
            "stopLossATR":  self.stopLossATR,
            "takeProfitATR": self.takeProfitATR,
            "maxHoldDays":  self.maxHoldDays,
        }


@dataclass
class StrategyRules:
    entry: list[str]
    exit:  list[str]
    risk:  RiskRules = field(default_factory=RiskRules)

    def to_dict(self) -> dict:
        return {"entry": self.entry, "exit": self.exit, "risk": self.risk.to_dict()}


@dataclass
class StrategyDefinition:
    name:     str
    universe: str
    factors:  list[FactorType]
    rules:    StrategyRules
    template: str
    params:   dict = field(default_factory=dict)
    id:       str  = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict:
        return {
            "id":       self.id,
            "name":     self.name,
            "universe": self.universe,
            "factors":  [f.value for f in self.factors],
            "rules":    self.rules.to_dict(),
            "template": self.template,
            "params":   self.params,
        }


@dataclass
class PeriodResult:
    period:             str
    start:              str
    end:                str
    total_return:       float = 0.0
    cagr:               float = 0.0
    sharpe:             float = 0.0
    max_drawdown:       float = 0.0
    num_trades:         int   = 0
    win_rate:           float = 0.0
    profit_factor:      float = 0.0
    symbols_with_trades: int  = 0

    def to_dict(self) -> dict:
        return {
            "period":              self.period,
            "start":               self.start,
            "end":                 self.end,
            "total_return":        self.total_return,
            "cagr":                self.cagr,
            "sharpe":              self.sharpe,
            "max_drawdown":        self.max_drawdown,
            "num_trades":          self.num_trades,
            "win_rate":            self.win_rate,
            "profit_factor":       self.profit_factor,
            "symbols_with_trades": self.symbols_with_trades,
        }


DEFAULT_FILTER_CONFIG: dict = {
    # ── Hard-failure thresholds ─────────────────────────────────────────────────
    "min_trades":                        30,
    "max_drawdown":                      0.25,
    "min_oos_sharpe":                    0.8,   # primary Sharpe gate (OOS period only)
    "min_profit_factor":                 1.2,
    "min_oos_return":                    0.0,
    "min_stocks":                        2,
    "max_recent_3m_loss":               -0.10,
    "oos_sharpe_stability_ratio":        0.5,
    # ── Optional hard failures (disabled by default) ────────────────────────────
    "require_positive_full_period_sharpe": False,
    "require_positive_train_sharpe":       False,
    # ── Warning thresholds (never hard-fail; produce PASSED_WITH_WARNINGS) ──────
    "min_full_period_sharpe_warning":    0.0,
    "min_train_sharpe_warning":          0.0,
}

DEFAULT_RANKING_WEIGHTS: dict = {
    "sharpe":    0.30,
    "return":    0.25,
    "drawdown":  0.20,
    "stability": 0.15,
    "recent":    0.10,
}
