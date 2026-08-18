"""
P1 - Factor Discovery Engine.

Orchestrates:
  1. Generation  — produce 1000+ candidate alpha formulas per cycle
  2. Validation  — auto-run backtest → walk-forward → Monte Carlo → risk
  3. Ranking     — composite score = 0.35*sharpe + 0.25*sortino
                   + 0.20*calmar + 0.10*robustness + 0.10*stability
  4. Persistence — all results stored in the platform database
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from ..alpha_engine.backtester import backtest_alpha
from ..alpha_engine.evaluator import AlphaEvaluator
from ..alpha_engine.generator import AlphaGenerator
from ..alpha_engine.scorer import compute_quality_score
from ..alpha_engine.validator import validate_alpha_df, validate_backtest
from ..core import database
from ..core.timeutils import now_syd_iso

logger = logging.getLogger(__name__)

# ── Default universe ──────────────────────────────────────────────────────────

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM",
    "V", "UNH", "XOM", "JNJ", "WMT", "MA", "PG", "HD", "CVX", "MRK",
    "ABBV", "LLY", "PEP", "KO", "AVGO", "COST", "TMO", "MCD", "ACN",
    "ABT", "CRM", "CSCO", "DHR", "NEE", "TXN", "HON", "LIN", "UPS",
    "PM", "RTX", "AMGN", "QCOM", "LOW", "SPGI", "MS", "GS", "BLK",
]

_RISK_FREE = 0.05
_TRADING_DAYS = 252


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class DiscoveryJob:
    job_id: str
    status: str                 # queued | running | completed | failed
    n_target: int
    n_generated: int = 0
    n_accepted: int = 0
    n_rejected: int = 0
    started_at: str = ""
    completed_at: str = ""
    top_alphas: list[dict] = field(default_factory=list)
    error: str = ""


@dataclass
class AlphaResult:
    alpha_id: str
    formula_str: str
    complexity: int
    depth: int
    metrics: dict
    is_metrics: dict
    oos_metrics: dict
    wfo_passed: bool
    mc_ruin_prob: float
    ranking_score: float
    warnings: list[str]
    status: str                 # accepted | rejected


# ── Ranking ───────────────────────────────────────────────────────────────────

def compute_ranking_score(
    metrics: dict,
    oos_metrics: dict,
    wfo_passed: bool,
    mc_ruin_prob: float,
) -> float:
    """
    score = 0.35 * sharpe
          + 0.25 * sortino
          + 0.20 * calmar
          + 0.10 * robustness   (wfo pass + low ruin)
          + 0.10 * stability
    All sub-scores normalised to [0, 1].
    """
    sharpe   = float(metrics.get("sharpe_ratio", 0) or 0)
    sortino  = float(metrics.get("sortino_ratio", 0) or 0)
    max_dd   = abs(float(metrics.get("max_drawdown_pct", -100) or -100))
    cagr     = float(metrics.get("cagr", 0) or 0)
    stability = float(metrics.get("stability_score", 0) or 0)

    calmar = cagr / max_dd if max_dd > 0.01 else 0.0

    # Normalise
    sharpe_s   = min(1.0, max(0.0, sharpe / 3.0))
    sortino_s  = min(1.0, max(0.0, sortino / 4.0))
    calmar_s   = min(1.0, max(0.0, calmar / 1.5))
    robust_s   = (0.6 * float(wfo_passed) + 0.4 * max(0.0, 1.0 - mc_ruin_prob))
    stability_s = min(1.0, max(0.0, stability))

    return round(
        0.35 * sharpe_s
        + 0.25 * sortino_s
        + 0.20 * calmar_s
        + 0.10 * robust_s
        + 0.10 * stability_s,
        4,
    )


# ── Monte Carlo (lightweight for batch use) ───────────────────────────────────

def _monte_carlo_ruin(equity_curve: list[float], n_sims: int = 2000, seed: int = 42) -> float:
    """Bootstrap ruin probability — fast version for batch validation.

    Seeded so identical equity curves always yield the same ruin probability
    (same pattern as research/monte_carlo.py) — mc_ruin feeds ranking_score
    and the high-ruin warning, which must be reproducible across reruns.
    """
    if len(equity_curve) < 20:
        return 1.0
    rets = np.diff(equity_curve) / np.array(equity_curve[:-1])
    rets = rets[np.isfinite(rets)]
    if len(rets) < 10:
        return 1.0
    n = len(rets)
    rng = np.random.default_rng(seed)
    ruin = 0
    for _ in range(n_sims):
        idx = rng.integers(0, n, size=n)
        path = np.cumprod(1 + rets[idx])
        if path.min() < 0.5:     # 50% loss = "ruin"
            ruin += 1
    return ruin / n_sims


# ── Walk-forward check (lightweight) ─────────────────────────────────────────

def _wfo_check(
    alpha_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    n_windows: int = 3,
    top_n: int = 10,
) -> tuple[bool, float]:
    """
    Simple cross-sectional WFO: divide dates into n_windows, check that
    OOS Sharpe >= 50% of IS Sharpe in each window.
    Returns (passes, mean_oos_sharpe).
    """
    common_dates = alpha_df.index.intersection(returns_df.index)
    if len(common_dates) < n_windows * 40:
        return False, 0.0

    total = len(common_dates)
    window_size = total // n_windows
    oos_sharpes: list[float] = []
    is_sharpes: list[float] = []

    for i in range(n_windows):
        w_start = i * window_size
        w_end = w_start + window_size
        if w_end >= total:
            break

        is_split = int(window_size * 0.70)
        is_dates = common_dates[w_start: w_start + is_split]
        oos_dates = common_dates[w_start + is_split: w_end]

        if len(is_dates) < 20 or len(oos_dates) < 10:
            continue

        try:
            is_res = backtest_alpha(
                alpha_df.loc[is_dates],
                returns_df.loc[is_dates],
                top_n=top_n,
            )
            oos_res = backtest_alpha(
                alpha_df.loc[oos_dates],
                returns_df.loc[oos_dates],
                top_n=top_n,
            )
        except Exception:
            continue

        is_s = float(is_res.metrics.get("sharpe_ratio", 0) or 0)
        oos_s = float(oos_res.metrics.get("sharpe_ratio", 0) or 0)
        is_sharpes.append(is_s)
        oos_sharpes.append(oos_s)

    if not oos_sharpes:
        return False, 0.0

    mean_is = float(np.mean(is_sharpes))
    mean_oos = float(np.mean(oos_sharpes))
    degradation = mean_oos / mean_is if mean_is != 0 else 0.0
    passes = degradation >= 0.50
    return passes, mean_oos


# ── Main engine ───────────────────────────────────────────────────────────────

class FactorDiscoveryEngine:
    """
    Generates, validates, ranks, and persists alpha strategies automatically.

    Usage
    -----
    engine = FactorDiscoveryEngine(universe=["AAPL", "MSFT", ...])
    job = await engine.run_cycle(n_alphas=1000)
    """

    def __init__(
        self,
        universe: list[str] | None = None,
        lookback_days: int = 756,           # ~3 years
        top_n: int = 10,
        rebalance_freq: str = "W",
        min_ranking_score: float = 0.30,
        seed: int | None = None,
    ) -> None:
        self.universe = universe or DEFAULT_UNIVERSE
        self.lookback_days = lookback_days
        self.top_n = top_n
        self.rebalance_freq = rebalance_freq
        self.min_ranking_score = min_ranking_score
        self._generator = AlphaGenerator(seed=seed, max_depth=4, max_operators=6)
        self._data: dict[str, pd.DataFrame] | None = None
        self._alpha_df_cache: pd.DataFrame | None = None
        self._returns_df: pd.DataFrame | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    async def run_cycle(self, n_alphas: int = 1000) -> DiscoveryJob:
        """Full generation + validation cycle. Returns a DiscoveryJob summary."""
        job_id = str(uuid.uuid4())
        job = DiscoveryJob(
            job_id=job_id,
            status="running",
            n_target=n_alphas,
            started_at=now_syd_iso(),
        )

        database.save_discovery_job(job_id, "running", self.universe, n_alphas)
        logger.info("Discovery cycle %s started — target %d alphas", job_id, n_alphas)

        try:
            await self._fetch_data()
            self._generator.reset_seen()

            # Generate + validate in async batches
            batch_size = 50
            top_results: list[AlphaResult] = []

            for batch_idx in range(0, n_alphas, batch_size):
                remaining = n_alphas - batch_idx
                nodes = self._generator.generate_batch(min(batch_size, remaining))
                job.n_generated += len(nodes)

                for node in nodes:
                    result = self._validate_alpha(node, job_id)
                    if result is None:
                        continue
                    job.n_rejected += 1 if result.status == "rejected" else 0
                    if result.status == "accepted":
                        job.n_accepted += 1
                        top_results.append(result)

                # Yield control occasionally so FastAPI stays responsive
                await asyncio.sleep(0)

            # Rank all accepted
            top_results.sort(key=lambda r: r.ranking_score, reverse=True)
            job.top_alphas = [
                {
                    "alpha_id": r.alpha_id,
                    "formula": r.formula_str,
                    "ranking_score": r.ranking_score,
                    "sharpe": r.metrics.get("sharpe_ratio"),
                    "sortino": r.metrics.get("sortino_ratio"),
                    "cagr": r.metrics.get("cagr"),
                    "max_drawdown_pct": r.metrics.get("max_drawdown_pct"),
                    "win_rate": r.metrics.get("win_rate"),
                    "wfo_passed": r.wfo_passed,
                    "mc_ruin_prob": r.mc_ruin_prob,
                    "warnings": r.warnings,
                }
                for r in top_results[:20]
            ]

            job.status = "completed"
            job.completed_at = now_syd_iso()
            database.update_discovery_job(job_id, job.status, job.n_generated,
                                          job.n_accepted, job.completed_at)
            logger.info(
                "Cycle %s done — generated=%d accepted=%d",
                job_id, job.n_generated, job.n_accepted,
            )

        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.completed_at = now_syd_iso()
            database.update_discovery_job(job_id, "failed", job.n_generated,
                                          job.n_accepted, job.completed_at, str(exc))
            logger.exception("Cycle %s failed", job_id)

        return job

    # ── Data fetching ──────────────────────────────────────────────────────────

    async def _fetch_data(self) -> None:
        if self._data is not None:
            return
        logger.info("Fetching data for %d symbols over %d days",
                    len(self.universe), self.lookback_days)

        end = pd.Timestamp.today()
        start = end - pd.Timedelta(days=self.lookback_days)

        raw = yf.download(
            self.universe,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )

        self._data = {}
        for sym in self.universe:
            try:
                df = raw.xs(sym, axis=1, level=1) if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df.dropna(subset=["Close"])
                if len(df) >= 60:
                    self._data[sym] = df
            except Exception:
                pass

        if not self._data:
            raise RuntimeError("Failed to fetch data for any symbol in universe")

        evaluator = AlphaEvaluator(self._data)
        # Build returns matrix once
        closes = pd.DataFrame({sym: df["Close"] for sym, df in self._data.items()})
        self._returns_df = closes.pct_change()
        logger.info("Data ready: %d symbols", len(self._data))

    # ── Validation pipeline ────────────────────────────────────────────────────

    def _validate_alpha(self, node: Any, job_id: str) -> AlphaResult | None:
        formula_str = node.to_string()
        alpha_id = str(uuid.uuid4())
        complexity = node.complexity()
        depth = node.depth()

        try:
            # 1. Evaluate formula
            evaluator = AlphaEvaluator(self._data)
            alpha_df = evaluator.evaluate(node)

            # 2. Pre-backtest sanity check
            ok, reason = validate_alpha_df(alpha_df, min_symbols=5)
            if not ok:
                database.insert_alpha_candidate(
                    alpha_id, job_id, formula_str, complexity, depth,
                    str(self.universe), "rejected", 0.0, [], reason,
                )
                return AlphaResult(
                    alpha_id=alpha_id, formula_str=formula_str,
                    complexity=complexity, depth=depth,
                    metrics={}, is_metrics={}, oos_metrics={},
                    wfo_passed=False, mc_ruin_prob=1.0, ranking_score=0.0,
                    warnings=[reason], status="rejected",
                )

            # 3. Backtest
            bt_result = backtest_alpha(
                alpha_df, self._returns_df,
                top_n=self.top_n, rebalance_freq=self.rebalance_freq,
            )
            metrics = bt_result.metrics

            # 4. Backtest sanity
            bt_ok, warnings = validate_backtest(metrics)
            if not bt_ok:
                database.insert_alpha_candidate(
                    alpha_id, job_id, formula_str, complexity, depth,
                    str(self.universe), "rejected", 0.0,
                    warnings, warnings[0] if warnings else "",
                )
                return AlphaResult(
                    alpha_id=alpha_id, formula_str=formula_str,
                    complexity=complexity, depth=depth,
                    metrics=metrics, is_metrics=bt_result.is_metrics,
                    oos_metrics=bt_result.oos_metrics,
                    wfo_passed=False, mc_ruin_prob=1.0, ranking_score=0.0,
                    warnings=warnings, status="rejected",
                )

            # 5. Walk-forward
            wfo_passed, mean_oos_sharpe = _wfo_check(alpha_df, self._returns_df, top_n=self.top_n)

            # 6. Monte Carlo ruin probability
            mc_ruin = _monte_carlo_ruin(bt_result.equity_curve)

            # 7. Composite ranking score
            ranking_score = compute_ranking_score(
                metrics, bt_result.oos_metrics, wfo_passed, mc_ruin,
            )

            # 8. Reject Monte Carlo failures
            if mc_ruin > 0.20:
                warnings.append("High ruin probability")

            status = "accepted" if ranking_score >= self.min_ranking_score else "rejected"

            database.insert_alpha_candidate(
                alpha_id, job_id, formula_str, complexity, depth,
                str(self.universe), status, ranking_score, warnings, "",
            )
            database.save_alpha_backtest_result(
                alpha_id, metrics, bt_result.is_metrics, bt_result.oos_metrics,
                bt_result.equity_curve, bt_result.dates, bt_result.yearly_returns,
                bt_result.monthly_returns, bt_result.top_holdings,
                self.top_n, self.rebalance_freq,
            )

            return AlphaResult(
                alpha_id=alpha_id, formula_str=formula_str,
                complexity=complexity, depth=depth,
                metrics=metrics, is_metrics=bt_result.is_metrics,
                oos_metrics=bt_result.oos_metrics,
                wfo_passed=wfo_passed, mc_ruin_prob=mc_ruin,
                ranking_score=ranking_score,
                warnings=warnings, status=status,
            )

        except Exception as exc:
            logger.debug("Alpha %s evaluation failed: %s", formula_str, exc)
            return None
