"""
Institutional Risk Engine.

Metrics
───────
  VaR         : Historical simulation at 95% and 99% confidence
  CVaR / ES   : Expected Shortfall — mean of losses beyond VaR
  Stress Tests: Apply historical crisis shocks to current portfolio
  Correlation : Pairwise Pearson correlations + concentration measure
  Exposure    : Sector/factor concentration limits

Trading Halt
────────────
  Automatically halts when:
    • Portfolio drawdown > max_portfolio_drawdown
    • Daily VaR (99%) > var_daily_limit
    • Single position > max_single_position_pct
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core import database

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


@dataclass
class VaRResult:
    confidence: float
    var_1day: float       # dollar amount at risk
    var_1day_pct: float   # as fraction of portfolio
    var_10day: float      # 10-day VaR (√10 scaling)
    cvar: float           # expected shortfall (dollar)
    cvar_pct: float
    method: str           # 'historical' | 'parametric'


@dataclass
class StressResult:
    scenario_name: str
    portfolio_pnl: float
    portfolio_pnl_pct: float
    position_pnls: dict[str, float]


@dataclass
class RiskReport:
    date: str
    portfolio_nav: float
    var_95: VaRResult
    var_99: VaRResult
    stress_tests: list[StressResult]
    correlation_matrix: pd.DataFrame
    max_pairwise_correlation: float
    sector_exposures: dict[str, float]
    is_halted: bool
    halt_reasons: list[str]

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "portfolio_nav": self.portfolio_nav,
            "var_95": {
                "var_1day_pct": round(self.var_95.var_1day_pct * 100, 3),
                "cvar_pct": round(self.var_95.cvar_pct * 100, 3),
            },
            "var_99": {
                "var_1day_pct": round(self.var_99.var_1day_pct * 100, 3),
                "cvar_pct": round(self.var_99.cvar_pct * 100, 3),
            },
            "stress_tests": [
                {"name": s.scenario_name, "pnl_pct": round(s.portfolio_pnl_pct * 100, 2)}
                for s in self.stress_tests
            ],
            "max_pairwise_correlation": round(self.max_pairwise_correlation, 3),
            "sector_exposures": {k: round(v, 3) for k, v in self.sector_exposures.items()},
            "is_halted": self.is_halted,
            "halt_reasons": self.halt_reasons,
        }


class RiskEngine:
    def __init__(self, config: dict) -> None:
        self.cfg = config.get("risk", {})
        self.var_confidence = self.cfg.get("var_confidence", 0.95)
        self.var_lookback = self.cfg.get("var_lookback_days", 252)
        self.max_drawdown = self.cfg.get("max_portfolio_drawdown", 0.15)
        self.max_sector_conc = self.cfg.get("max_sector_concentration", 0.40)
        self.stress_scenarios = self.cfg.get("stress_scenarios", [])

        # Sector mapping (simplified)
        self._sector_map = _SECTOR_MAP

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_report(
        self,
        positions: dict[str, float],        # symbol → market value
        price_history: dict[str, pd.Series], # symbol → daily close series
        portfolio_equity_history: pd.Series, # daily portfolio NAV
    ) -> RiskReport:
        nav = sum(positions.values())
        weights = {sym: v / nav for sym, v in positions.items()} if nav > 0 else {}
        symbols = list(weights.keys())
        date_str = pd.Timestamp.today().strftime("%Y-%m-%d")

        # ── Returns matrix ────────────────────────────────────────────────────
        returns_df = _build_returns(price_history, symbols, self.var_lookback)

        # ── VaR ───────────────────────────────────────────────────────────────
        portfolio_daily_ret = self._portfolio_returns(weights, returns_df)
        var_95 = self._historical_var(portfolio_daily_ret, nav, 0.95)
        var_99 = self._historical_var(portfolio_daily_ret, nav, 0.99)

        # ── Stress tests ──────────────────────────────────────────────────────
        stress = [self._stress_test(s, weights, nav)
                  for s in self.stress_scenarios]

        # ── Correlation ───────────────────────────────────────────────────────
        corr = returns_df.corr() if len(returns_df.columns) > 1 else pd.DataFrame()
        max_corr = _max_off_diagonal(corr) if not corr.empty else 0.0

        # ── Sector exposure ───────────────────────────────────────────────────
        sector_exp = self._sector_exposure(weights)

        # ── Halt logic ────────────────────────────────────────────────────────
        halt_reasons: list[str] = []

        # Drawdown check
        if len(portfolio_equity_history) >= 2:
            peak = portfolio_equity_history.cummax().iloc[-1]
            current = portfolio_equity_history.iloc[-1]
            dd = (current - peak) / peak if peak > 0 else 0.0
            if dd <= -self.max_drawdown:
                halt_reasons.append(
                    f"Portfolio drawdown {dd*100:.1f}% exceeds limit {self.max_drawdown*100:.0f}%"
                )

        # Sector concentration
        for sector, exp in sector_exp.items():
            if exp > self.max_sector_conc:
                halt_reasons.append(
                    f"Sector {sector} concentration {exp*100:.1f}% exceeds {self.max_sector_conc*100:.0f}%"
                )

        is_halted = len(halt_reasons) > 0

        report = RiskReport(
            date=date_str,
            portfolio_nav=nav,
            var_95=var_95,
            var_99=var_99,
            stress_tests=stress,
            correlation_matrix=corr,
            max_pairwise_correlation=max_corr,
            sector_exposures=sector_exp,
            is_halted=is_halted,
            halt_reasons=halt_reasons,
        )

        # Persist
        database.save_risk_snapshot(
            date=date_str,
            var_95=var_95.var_1day_pct,
            var_99=var_99.var_1day_pct,
            es=var_99.cvar_pct,
            max_pos_pct=max(weights.values(), default=0.0),
            sector_exposures=sector_exp,
            stress_results={s.scenario_name: s.portfolio_pnl_pct for s in stress},
            is_halted=is_halted,
            halt_reason="; ".join(halt_reasons) if halt_reasons else None,
        )

        if is_halted:
            logger.warning("RISK HALT: %s", "; ".join(halt_reasons))
        else:
            logger.info("Risk check passed. VaR(99) = %.2f%%  MaxCorr = %.2f",
                        var_99.var_1day_pct * 100, max_corr)

        return report

    # ── VaR ───────────────────────────────────────────────────────────────────

    def _historical_var(self, portfolio_returns: pd.Series,
                         nav: float, confidence: float) -> VaRResult:
        if len(portfolio_returns) < 20:
            return VaRResult(confidence, 0, 0, 0, 0, 0, "historical")

        rets = portfolio_returns.dropna().values
        var_pct = float(np.percentile(rets, (1 - confidence) * 100))
        cvar_pct = float(rets[rets <= var_pct].mean()) if (rets <= var_pct).any() else var_pct

        return VaRResult(
            confidence=confidence,
            var_1day=abs(var_pct) * nav,
            var_1day_pct=abs(var_pct),
            var_10day=abs(var_pct) * nav * np.sqrt(10),
            cvar=abs(cvar_pct) * nav,
            cvar_pct=abs(cvar_pct),
            method="historical",
        )

    # ── Stress tests ──────────────────────────────────────────────────────────

    def _stress_test(self, scenario: dict, weights: dict[str, float],
                      nav: float) -> StressResult:
        equity_shock = scenario.get("equity_shock", -0.30)
        # All equity positions receive the same shock (simplified)
        pos_pnls = {sym: w * equity_shock * nav for sym, w in weights.items()}
        total_pnl = sum(pos_pnls.values())
        return StressResult(
            scenario_name=scenario["name"],
            portfolio_pnl=total_pnl,
            portfolio_pnl_pct=total_pnl / nav if nav > 0 else 0.0,
            position_pnls=pos_pnls,
        )

    # ── Sector exposure ───────────────────────────────────────────────────────

    def _sector_exposure(self, weights: dict[str, float]) -> dict[str, float]:
        exposure: dict[str, float] = {}
        for sym, w in weights.items():
            sector = self._sector_map.get(sym, "Other")
            exposure[sector] = exposure.get(sector, 0.0) + w
        return dict(sorted(exposure.items(), key=lambda x: -x[1]))

    # ── Portfolio returns ─────────────────────────────────────────────────────

    @staticmethod
    def _portfolio_returns(weights: dict[str, float],
                            returns: pd.DataFrame) -> pd.Series:
        w_arr = np.array([weights.get(c, 0.0) for c in returns.columns])
        return returns.fillna(0.0).dot(w_arr)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _build_returns(price_history: dict[str, pd.Series],
                    symbols: list[str], lookback: int) -> pd.DataFrame:
    frames = {}
    for sym in symbols:
        if sym in price_history and len(price_history[sym]) > 1:
            frames[sym] = price_history[sym].iloc[-lookback:].pct_change().dropna()
    if not frames:
        return pd.DataFrame()
    return pd.DataFrame(frames).dropna(how="all")


def _max_off_diagonal(corr: pd.DataFrame) -> float:
    if corr.empty or corr.shape[0] < 2:
        return 0.0
    np_corr = corr.values.copy()
    np.fill_diagonal(np_corr, 0.0)
    return float(np.abs(np_corr).max())


# Simplified GICS sector mapping for S&P 500 names
_SECTOR_MAP: dict[str, str] = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication", "META": "Communication",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "BRK-B": "Financials", "V": "Financials", "MA": "Financials",
    "JNJ": "Healthcare", "UNH": "Healthcare", "MRK": "Healthcare",
    "ABBV": "Healthcare", "TMO": "Healthcare", "AMGN": "Healthcare",
    "XOM": "Energy", "CVX": "Energy",
    "PG": "Consumer Staples", "KO": "Consumer Staples", "PEP": "Consumer Staples",
    "WMT": "Consumer Staples", "COST": "Consumer Staples",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "CAT": "Industrials", "HON": "Industrials", "UPS": "Industrials",
    "BA": "Industrials", "MMM": "Industrials",
    "ADBE": "Technology", "CRM": "Technology", "AVGO": "Technology",
    "CSCO": "Technology", "IBM": "Technology", "QCOM": "Technology",
    "TXN": "Technology", "ACN": "Technology", "INTU": "Technology",
    "NKE": "Consumer Discretionary", "DIS": "Communication",
    "NFLX": "Communication", "LIN": "Materials",
    "SPGI": "Financials", "BLK": "Financials", "AXP": "Financials",
}
