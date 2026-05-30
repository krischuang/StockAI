"""
Alpha Validation Framework — statistical rigor before a strategy touches capital.

Tests performed
───────────────
  1. Returns significance    — t-test (H0: mean daily return = 0), p-value
  2. Bootstrap Sharpe CI     — 10,000 resamples of daily returns → 95% CI
  3. Information Ratio       — excess return vs benchmark / tracking error
  4. Alpha decay             — linear trend in rolling 60-day Sharpe
  5. Regime analysis         — Sharpe in bull / bear / sideways markets
  6. CUSUM degradation test  — detect structural break in performance stream
  7. Multi-period table       — monthly / quarterly Sharpe and return

Recommendation logic
────────────────────
  CONTINUE  — All tests green, performance stable or improving
  WATCH     — Minor concerns; continue but monitor closely
  REDUCE    — Significant deterioration; cut allocation by 50%
  PAUSE     — Hard failure on one or more tests; stop trading, review
  RETIRE    — Chronic underperformance across multiple windows
"""

import logging
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from ..core import database

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class SignificanceResult:
    t_statistic: float
    p_value: float
    is_significant: bool         # p < 0.05
    mean_daily_return: float
    std_daily_return: float


@dataclass
class SharpeCIResult:
    point_estimate: float
    ci_low: float               # 2.5th percentile
    ci_high: float              # 97.5th percentile
    ci_includes_zero: bool


@dataclass
class RegimeResult:
    bull_sharpe: float
    bear_sharpe: float
    sideways_sharpe: float
    bull_days: int
    bear_days: int
    sideways_days: int


@dataclass
class CUSUMResult:
    cusum_series: pd.Series
    alert_triggered: bool
    alert_date: str | None
    deterioration_magnitude: float   # how far below zero at worst point


@dataclass
class PeriodRow:
    period: str          # "2024-01", "Q1 2024"
    n_days: int
    return_pct: float
    sharpe: float
    max_dd: float


@dataclass
class AlphaReport:
    strategy_id: str
    validated_at: str
    significance: SignificanceResult
    sharpe_ci: SharpeCIResult
    information_ratio: float
    alpha_decay_slope: float         # positive = improving, negative = decaying
    regime: RegimeResult
    cusum: CUSUMResult
    period_table: list[PeriodRow]
    recommendation: str             # CONTINUE | WATCH | REDUCE | PAUSE | RETIRE
    recommendation_reasons: list[str]

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "validated_at": self.validated_at,
            "p_value": self.significance.p_value,
            "is_significant": self.significance.is_significant,
            "sharpe_ci_low": self.sharpe_ci.ci_low,
            "sharpe_ci_high": self.sharpe_ci.ci_high,
            "information_ratio": self.information_ratio,
            "alpha_decay_slope": self.alpha_decay_slope,
            "regime_bull_sharpe": self.regime.bull_sharpe,
            "regime_bear_sharpe": self.regime.bear_sharpe,
            "cusum_alert": self.cusum.alert_triggered,
            "recommendation": self.recommendation,
            "recommendation_reasons": self.recommendation_reasons,
        }

    def print_report(self) -> None:
        print("\n" + "=" * 65)
        print(f"  ALPHA VALIDATION — {self.strategy_id}")
        print("=" * 65)
        print(f"  Recommendation      : {self.recommendation}")
        for r in self.recommendation_reasons:
            print(f"    • {r}")
        print("-" * 65)
        sig = self.significance
        print(f"  Returns Significance:")
        print(f"    t-stat={sig.t_statistic:.3f}  p-value={sig.p_value:.4f}  "
              f"{'✓ SIGNIFICANT' if sig.is_significant else '✗ NOT significant'}")
        ci = self.sharpe_ci
        print(f"  Sharpe 95% CI       : [{ci.ci_low:.2f}, {ci.ci_high:.2f}]"
              f"  {'✗ includes zero' if ci.ci_includes_zero else '✓ positive'}")
        print(f"  Information Ratio   : {self.information_ratio:.3f}")
        print(f"  Alpha Decay Slope   : {self.alpha_decay_slope:+.4f} per day"
              f"  {'⚠ DECAYING' if self.alpha_decay_slope < -0.001 else '✓ stable'}")
        r = self.regime
        print(f"  Regime Sharpe:")
        print(f"    Bull   : {r.bull_sharpe:+.2f} ({r.bull_days} days)")
        print(f"    Bear   : {r.bear_sharpe:+.2f} ({r.bear_days} days)")
        print(f"    Sideways: {r.sideways_sharpe:+.2f} ({r.sideways_days} days)")
        print(f"  CUSUM Alert         : {'⚠ YES' if self.cusum.alert_triggered else '✓ NO'}")
        if self.period_table:
            print("-" * 65)
            print("  PERIOD TABLE:")
            print(f"    {'Period':<12} {'Return':>8} {'Sharpe':>8} {'MaxDD':>8}")
            for row in self.period_table[-6:]:  # last 6 periods
                print(f"    {row.period:<12} {row.return_pct*100:>7.1f}% "
                      f"{row.sharpe:>8.2f} {row.max_dd*100:>7.1f}%")
        print("=" * 65 + "\n")


# ── Validator ─────────────────────────────────────────────────────────────────

class AlphaValidator:
    def __init__(
        self,
        rolling_window: int = 60,
        cusum_threshold: float = -2.0,
        n_bootstrap: int = 10_000,
        rng_seed: int = 42,
    ) -> None:
        self.rolling_window = rolling_window
        self.cusum_threshold = cusum_threshold
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(rng_seed)

    def validate(
        self,
        equity: pd.Series,
        strategy_id: str = "unknown",
        benchmark: pd.Series | None = None,
    ) -> AlphaReport:
        """
        Parameters
        ----------
        equity      : Portfolio NAV indexed by date (DatetimeIndex or string index)
        strategy_id : For persistence
        benchmark   : Benchmark NAV series (same index as equity). Defaults to flat.
        """
        daily_ret = equity.pct_change().dropna()
        if len(daily_ret) < 30:
            raise ValueError(f"Need ≥ 30 daily returns, got {len(daily_ret)}")

        # Align benchmark
        if benchmark is not None:
            bench_ret = benchmark.pct_change().dropna().reindex(daily_ret.index).fillna(0.0)
        else:
            bench_ret = pd.Series(0.0, index=daily_ret.index)

        # ── Run all tests ─────────────────────────────────────────────────────
        sig    = self._significance_test(daily_ret)
        sharpe_ci = self._bootstrap_sharpe_ci(daily_ret)
        ir     = self._information_ratio(daily_ret, bench_ret)
        decay  = self._alpha_decay(daily_ret)
        regime = self._regime_analysis(daily_ret, bench_ret)
        cusum  = self._cusum_test(daily_ret)
        periods = self._period_table(equity)

        recommendation, reasons = self._recommend(sig, sharpe_ci, ir, decay, cusum, regime)

        report = AlphaReport(
            strategy_id=strategy_id,
            validated_at=pd.Timestamp.utcnow().isoformat(),
            significance=sig,
            sharpe_ci=sharpe_ci,
            information_ratio=ir,
            alpha_decay_slope=decay,
            regime=regime,
            cusum=cusum,
            period_table=periods,
            recommendation=recommendation,
            recommendation_reasons=reasons,
        )

        # Persist
        try:
            database.save_alpha_report(
                strategy_id=strategy_id,
                p_value=sig.p_value,
                sharpe_ci=(sharpe_ci.ci_low, sharpe_ci.ci_high),
                ir=ir,
                rolling_trend=decay,
                regime_bull=regime.bull_sharpe,
                regime_bear=regime.bear_sharpe,
                cusum_alert=cusum.alert_triggered,
                recommendation=recommendation,
                full_report=report.to_dict(),
            )
        except Exception as e:
            logger.warning("Could not persist alpha report: %s", e)

        return report

    # ── Tests ─────────────────────────────────────────────────────────────────

    def _significance_test(self, returns: pd.Series) -> SignificanceResult:
        arr = returns.dropna().values
        t_stat, p_value = stats.ttest_1samp(arr, popmean=0.0)
        return SignificanceResult(
            t_statistic=float(t_stat),
            p_value=float(p_value),
            is_significant=float(p_value) < 0.05,
            mean_daily_return=float(arr.mean()),
            std_daily_return=float(arr.std()),
        )

    def _bootstrap_sharpe_ci(self, returns: pd.Series) -> SharpeCIResult:
        arr = returns.dropna().values
        n = len(arr)
        rf_daily = 0.05 / TRADING_DAYS

        sharpes = np.empty(self.n_bootstrap)
        for i in range(self.n_bootstrap):
            sample = self.rng.choice(arr, size=n, replace=True)
            excess = sample - rf_daily
            std = excess.std()
            sharpes[i] = (excess.mean() / std * np.sqrt(TRADING_DAYS)) if std > 1e-9 else 0.0

        point = float(np.mean(sharpes))
        ci_low = float(np.percentile(sharpes, 2.5))
        ci_high = float(np.percentile(sharpes, 97.5))

        return SharpeCIResult(
            point_estimate=point,
            ci_low=ci_low,
            ci_high=ci_high,
            ci_includes_zero=ci_low <= 0 <= ci_high,
        )

    def _information_ratio(self, returns: pd.Series, bench_returns: pd.Series) -> float:
        active = (returns - bench_returns).dropna()
        if len(active) < 10 or active.std() < 1e-9:
            return 0.0
        return float(active.mean() / active.std() * np.sqrt(TRADING_DAYS))

    def _alpha_decay(self, returns: pd.Series) -> float:
        """
        Fit a linear trend to the rolling Sharpe series.
        Returns the slope: positive = improving, negative = decaying.
        """
        rolling_sharpe = returns.rolling(self.rolling_window).apply(
            lambda r: r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 1e-9 else 0.0,
            raw=True,
        ).dropna()

        if len(rolling_sharpe) < 10:
            return 0.0

        x = np.arange(len(rolling_sharpe))
        slope, _, _, _, _ = stats.linregress(x, rolling_sharpe.values)
        return float(slope)

    def _regime_analysis(self, returns: pd.Series, bench_returns: pd.Series) -> RegimeResult:
        """
        Classify days using rolling 20-day benchmark return:
          Bull     : benchmark 20d return > +3%
          Bear     : benchmark 20d return < -3%
          Sideways : between
        """
        bench_20d = bench_returns.rolling(20).sum().reindex(returns.index)

        bull_mask   = bench_20d > 0.03
        bear_mask   = bench_20d < -0.03
        side_mask   = ~bull_mask & ~bear_mask

        def _ann_sharpe(r: pd.Series) -> float:
            r = r.dropna()
            if len(r) < 5 or r.std() < 1e-9:
                return 0.0
            return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS))

        return RegimeResult(
            bull_sharpe=_ann_sharpe(returns[bull_mask]),
            bear_sharpe=_ann_sharpe(returns[bear_mask]),
            sideways_sharpe=_ann_sharpe(returns[side_mask]),
            bull_days=int(bull_mask.sum()),
            bear_days=int(bear_mask.sum()),
            sideways_days=int(side_mask.sum()),
        )

    def _cusum_test(self, returns: pd.Series) -> CUSUMResult:
        """
        Cumulative sum of standardised returns.
        Alert when CUSUM dips below cusum_threshold × std.
        """
        r = returns.dropna()
        mu = float(r.mean())
        sigma = float(r.std())
        if sigma < 1e-9:
            return CUSUMResult(pd.Series(dtype=float), False, None, 0.0)

        std_ret = (r - mu) / sigma
        cusum = std_ret.cumsum()
        min_cusum = float(cusum.min())
        alert = min_cusum < self.cusum_threshold

        alert_date: str | None = None
        if alert:
            alert_date = str(cusum.idxmin())

        return CUSUMResult(
            cusum_series=cusum,
            alert_triggered=alert,
            alert_date=alert_date,
            deterioration_magnitude=min_cusum,
        )

    def _period_table(self, equity: pd.Series) -> list[PeriodRow]:
        if not isinstance(equity.index, pd.DatetimeIndex):
            try:
                equity = equity.copy()
                equity.index = pd.to_datetime(equity.index)
            except Exception:
                return []

        rows: list[PeriodRow] = []
        monthly = equity.resample("ME").last().dropna()

        for i in range(1, len(monthly)):
            start_nav = float(monthly.iloc[i - 1])
            end_nav = float(monthly.iloc[i])
            period_label = monthly.index[i].strftime("%Y-%m")

            # Slice daily equity for this month
            m_start = monthly.index[i - 1]
            m_end = monthly.index[i]
            month_equity = equity.loc[
                (equity.index >= m_start) & (equity.index <= m_end)
            ]

            if len(month_equity) < 2:
                continue

            daily_ret = month_equity.pct_change().dropna()
            sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(TRADING_DAYS)) \
                if daily_ret.std() > 1e-9 else 0.0

            peak = month_equity.cummax()
            max_dd = float(((month_equity - peak) / peak).min())

            rows.append(PeriodRow(
                period=period_label,
                n_days=len(daily_ret),
                return_pct=end_nav / start_nav - 1,
                sharpe=sharpe,
                max_dd=max_dd,
            ))

        return rows

    # ── Recommendation engine ─────────────────────────────────────────────────

    def _recommend(
        self,
        sig: SignificanceResult,
        sharpe_ci: SharpeCIResult,
        ir: float,
        decay: float,
        cusum: CUSUMResult,
        regime: RegimeResult,
    ) -> tuple[str, list[str]]:
        score = 0
        reasons: list[str] = []

        # +2 points each for green signals
        if sig.is_significant:
            score += 2
        else:
            reasons.append(f"Returns not statistically significant (p={sig.p_value:.3f})")

        if not sharpe_ci.ci_includes_zero:
            score += 2
            reasons.append(f"Sharpe CI [{sharpe_ci.ci_low:.2f}, {sharpe_ci.ci_high:.2f}] — positive edge confirmed")
        else:
            reasons.append(f"Sharpe 95% CI includes zero — edge uncertain")

        if ir > 0.30:
            score += 1
        elif ir < 0:
            score -= 1
            reasons.append(f"Negative Information Ratio ({ir:.2f}) vs benchmark")

        if decay > 0:
            score += 1
        elif decay < -0.002:
            score -= 2
            reasons.append(f"Alpha decaying — rolling Sharpe slope {decay:+.4f}/day")

        if not cusum.alert_triggered:
            score += 1
        else:
            score -= 2
            reasons.append(f"CUSUM structural break detected at {cusum.alert_date}")

        if regime.bear_sharpe > 0:
            score += 1
            reasons.append(f"Strategy profitable in bear markets (Sharpe={regime.bear_sharpe:.2f})")
        elif regime.bear_sharpe < -0.5:
            score -= 1
            reasons.append(f"Significant bear-market losses (Sharpe={regime.bear_sharpe:.2f})")

        # Map score to recommendation
        if score >= 6:
            rec = "CONTINUE"
            if not reasons:
                reasons.append("All validation tests passed — strong statistical edge")
        elif score >= 4:
            rec = "WATCH"
            if not reasons:
                reasons.append("Edge present but monitor for deterioration")
        elif score >= 2:
            rec = "REDUCE"
        elif score >= 0:
            rec = "PAUSE"
        else:
            rec = "RETIRE"
            reasons.append("Chronic negative indicators across multiple tests")

        return rec, reasons
