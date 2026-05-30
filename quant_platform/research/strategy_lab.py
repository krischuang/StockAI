"""
Strategy Lab — the research orchestrator.

Full pipeline:
  1. Backtest with configured params.
  2. Parameter optimisation (Bayesian via Optuna).
  3. Walk-forward validation (out-of-sample test).
  4. Monte Carlo simulation (drawdown / ruin risk).
  5. Persist all results to the database.
"""

import logging
from typing import Type

import pandas as pd
import yfinance as yf

from ..core import database
from ..strategies.base import BaseStrategy
from .backtester import Backtester, BacktestResult
from .metrics import Metrics
from .monte_carlo import MonteCarloEngine, MonteCarloResult
from .optimizer import ParameterOptimizer
from .walk_forward import WalkForwardEngine, WFOResult

logger = logging.getLogger(__name__)


class StrategyLab:
    def __init__(self, config: dict) -> None:
        self.cfg = config
        self.research_cfg = config.get("research", {})
        self.risk_cfg = config.get("risk", {})
        self.bt_cfg = {
            "starting_capital": self.risk_cfg.get("starting_capital", 100_000),
            "commission_rate": config.get("execution", {}).get("commission_rate", 0.001),
            "slippage_pct": config.get("execution", {}).get("slippage_pct", 0.001),
            "max_position_pct": self.risk_cfg.get("max_position_pct", 0.20),
        }
        self.validation_cfg = self.research_cfg.get("validation", {})
        database.init(config["platform"]["database"])

    # ── Data fetching ─────────────────────────────────────────────────────────

    def fetch_data(
        self,
        symbols: list[str],
        days: int | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        if days and not start:
            end_dt = pd.Timestamp.today()
            start_dt = end_dt - pd.Timedelta(days=days)
            start = start_dt.strftime("%Y-%m-%d")
            end = end_dt.strftime("%Y-%m-%d")

        logger.info("Fetching %d symbols  %s → %s", len(symbols), start, end)
        data: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                df = yf.download(sym, start=start, end=end, auto_adjust=True,
                                 progress=False, threads=False)
                if df.empty:
                    logger.warning("No data for %s", sym)
                    continue
                df.columns = [c.lower() for c in df.columns]
                df.index = pd.to_datetime(df.index)
                data[sym] = df
            except Exception as e:
                logger.error("Failed to fetch %s: %s", sym, e)
        logger.info("Fetched %d symbols", len(data))
        return data

    # ── Full research pipeline ────────────────────────────────────────────────

    def run_full_pipeline(
        self,
        strategy_class: Type[BaseStrategy],
        symbols: list[str],
        days: int | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict:
        data = self.fetch_data(symbols, days=days, start=start, end=end)
        if not data:
            raise RuntimeError("No data available")

        strategy_id = database.upsert_strategy(
            name=strategy_class.name,
            strategy_type="custom",
            parameters={},
            status="research",
        )

        results: dict = {"strategy_id": strategy_id, "strategy": strategy_class.name}

        # ── Step 1: Baseline backtest ─────────────────────────────────────────
        logger.info("=== Step 1/4: Baseline backtest ===")
        baseline = self.backtest(strategy_class, data)
        results["baseline"] = baseline.to_dict()
        self._persist_backtest(strategy_id, baseline)

        # ── Step 2: Parameter optimisation ────────────────────────────────────
        logger.info("=== Step 2/4: Parameter optimisation ===")
        opt_cfg = self.research_cfg.get("optimizer", {})
        optimizer = ParameterOptimizer(
            n_trials=opt_cfg.get("n_trials", 100),
            timeout_seconds=opt_cfg.get("timeout_seconds", 300),
            backtester_cfg=self.bt_cfg,
        )
        instance = strategy_class()
        best_params, is_sharpe = optimizer.run(strategy_class, data,
                                               instance.get_parameter_space())
        results["optimised_params"] = best_params
        results["optimised_is_sharpe"] = is_sharpe
        logger.info("Best params: %s  IS Sharpe: %.3f", best_params, is_sharpe)

        # ── Step 3: Walk-forward validation ───────────────────────────────────
        logger.info("=== Step 3/4: Walk-forward validation ===")
        wfo_cfg = self.research_cfg.get("walk_forward", {})
        wfo = WalkForwardEngine(
            n_windows=wfo_cfg.get("n_windows", 5),
            is_pct=wfo_cfg.get("is_pct", 0.70),
            anchored=wfo_cfg.get("anchored", False),
            n_opt_trials=max(10, opt_cfg.get("n_trials", 100) // 5),
            backtester_cfg=self.bt_cfg,
            validation_cfg=self.validation_cfg,
        )
        try:
            wfo_result: WFOResult = wfo.run(strategy_class, data, best_params)
            results["wfo"] = wfo_result.to_dict()
            database.save_wfo_result(
                strategy_id=strategy_id,
                oos_metrics=wfo_result.oos_metrics.to_dict(),
                window_details=[{
                    "window": w.window_index, "is_sharpe": w.is_sharpe,
                    "oos_sharpe": w.oos_sharpe, "best_params": w.best_params,
                } for w in wfo_result.window_results],
                sharpe_degradation=wfo_result.mean_sharpe_degradation,
                passes=wfo_result.passes_validation,
            )
        except Exception as e:
            logger.error("WFO failed: %s", e)
            results["wfo"] = {"error": str(e)}

        # ── Step 4: Monte Carlo simulation ────────────────────────────────────
        logger.info("=== Step 4/4: Monte Carlo simulation ===")
        mc_cfg = self.research_cfg.get("monte_carlo", {})
        mc = MonteCarloEngine(
            n_simulations=mc_cfg.get("n_simulations", 10_000),
            starting_capital=self.bt_cfg.get("starting_capital", 100_000),
        )
        try:
            mc_result: MonteCarloResult = mc.run(baseline.trades)
            results["monte_carlo"] = mc_result.to_dict()
            mc_result.print_summary()
        except Exception as e:
            logger.error("Monte Carlo failed: %s", e)
            results["monte_carlo"] = {"error": str(e)}

        # ── Final verdict ──────────────────────────────────────────────────────
        wfo_passes = results.get("wfo", {}).get("passes_validation", False)
        baseline_valid = baseline.is_valid
        results["overall_verdict"] = "APPROVED" if (wfo_passes and baseline_valid) else "REJECTED"
        results["verdict_reason"] = (
            baseline.validation_notes if not baseline_valid
            else results.get("wfo", {}).get("notes", [])
        )

        logger.info("=== Pipeline complete: %s ===", results["overall_verdict"])
        self._print_summary(results)
        return results

    # ── Individual operations ─────────────────────────────────────────────────

    def backtest(
        self,
        strategy_class: Type[BaseStrategy],
        data: dict[str, pd.DataFrame],
        params: dict | None = None,
    ) -> BacktestResult:
        strategy = strategy_class(**(params or {}))
        bt = Backtester(**self.bt_cfg, validation_cfg=self.validation_cfg)
        return bt.run(strategy, data)

    def optimise(
        self,
        strategy_class: Type[BaseStrategy],
        data: dict[str, pd.DataFrame],
    ) -> tuple[dict, float]:
        opt_cfg = self.research_cfg.get("optimizer", {})
        optimizer = ParameterOptimizer(
            n_trials=opt_cfg.get("n_trials", 100),
            backtester_cfg=self.bt_cfg,
        )
        instance = strategy_class()
        return optimizer.run(strategy_class, data, instance.get_parameter_space())

    def walk_forward(
        self,
        strategy_class: Type[BaseStrategy],
        data: dict[str, pd.DataFrame],
        base_params: dict | None = None,
    ) -> WFOResult:
        wfo_cfg = self.research_cfg.get("walk_forward", {})
        wfo = WalkForwardEngine(
            n_windows=wfo_cfg.get("n_windows", 5),
            is_pct=wfo_cfg.get("is_pct", 0.70),
            backtester_cfg=self.bt_cfg,
            validation_cfg=self.validation_cfg,
        )
        return wfo.run(strategy_class, data, base_params)

    def monte_carlo(self, trades: list[dict]) -> MonteCarloResult:
        mc_cfg = self.research_cfg.get("monte_carlo", {})
        mc = MonteCarloEngine(
            n_simulations=mc_cfg.get("n_simulations", 10_000),
            starting_capital=self.bt_cfg.get("starting_capital", 100_000),
        )
        return mc.run(trades)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _persist_backtest(self, strategy_id: str, result: BacktestResult) -> str:
        return database.save_backtest(
            strategy_id=strategy_id,
            data_start=result.data_start,
            data_end=result.data_end,
            params=result.params,
            metrics=result.metrics.to_dict(),
            equity_curve=result.equity_curve.reset_index().values.tolist(),
            trades=result.trades[:500],  # store last 500 trades
            is_valid=result.is_valid,
            validation_notes=result.validation_notes,
        )

    def _print_summary(self, results: dict) -> None:
        verdict = results.get("overall_verdict", "UNKNOWN")
        print("\n" + "=" * 60)
        print(f"  STRATEGY LAB REPORT — {results.get('strategy', '?')}")
        print("=" * 60)
        print(f"  Verdict          : {verdict}")
        baseline_m = results.get("baseline", {}).get("metrics", {})
        if baseline_m:
            print(f"  Baseline Sharpe  : {baseline_m.get('sharpe', 0):.3f}")
            print(f"  Baseline CAGR    : {baseline_m.get('cagr', 0)*100:.1f}%")
            print(f"  Max Drawdown     : {baseline_m.get('max_drawdown', 0)*100:.1f}%")
        wfo = results.get("wfo", {})
        if wfo and "oos_metrics" in wfo:
            oos_m = wfo["oos_metrics"]
            print(f"  OOS Sharpe       : {oos_m.get('sharpe', 0):.3f}")
            print(f"  OOS CAGR         : {oos_m.get('cagr', 0)*100:.1f}%")
            print(f"  Sharpe Degradation: {wfo.get('mean_sharpe_degradation', 0):.2f}")
        print("=" * 60 + "\n")
