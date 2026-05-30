"""
Bayesian hyperparameter optimisation using Optuna.

Objective: maximise Sharpe ratio on in-sample data.
The walk-forward engine applies the optimal params to OOS data separately.
"""

import logging
from typing import Type

import optuna
import pandas as pd

from ..strategies.base import BaseStrategy, ParameterSpace
from .backtester import Backtester

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


class ParameterOptimizer:
    def __init__(
        self,
        n_trials: int = 100,
        timeout_seconds: int = 300,
        backtester_cfg: dict | None = None,
        sampler: str = "tpe",
    ) -> None:
        self.n_trials = n_trials
        self.timeout_seconds = timeout_seconds
        self.backtester_cfg = backtester_cfg or {}
        self.sampler = sampler

    def run(
        self,
        strategy_class: Type[BaseStrategy],
        data: dict[str, pd.DataFrame],
        param_space: ParameterSpace,
    ) -> tuple[dict, float]:
        """
        Returns
        -------
        best_params : dict
        best_sharpe : float  (in-sample)
        """
        if not param_space.params:
            # No parameters to optimise — run once with defaults
            strategy = strategy_class()
            bt = Backtester(**self.backtester_cfg)
            try:
                result = bt.run(strategy, data)
                return strategy.get_parameters(), result.metrics.sharpe
            except Exception as e:
                logger.warning("Single backtest failed: %s", e)
                return {}, 0.0

        sampler_obj = optuna.samplers.TPESampler(seed=42) if self.sampler == "tpe" else optuna.samplers.RandomSampler()
        study = optuna.create_study(direction="maximize", sampler=sampler_obj)
        study.optimize(
            lambda trial: self._objective(trial, strategy_class, data, param_space),
            n_trials=self.n_trials,
            timeout=self.timeout_seconds,
            show_progress_bar=False,
        )

        best = study.best_trial
        best_params = best.params
        best_sharpe = best.value if best.value is not None else 0.0
        logger.info("Optimisation complete: best Sharpe=%.3f  params=%s", best_sharpe, best_params)
        return best_params, best_sharpe

    def _objective(self, trial: optuna.Trial, strategy_class: Type[BaseStrategy],
                   data: dict[str, pd.DataFrame], space: ParameterSpace) -> float:
        params: dict = {}
        for name, bounds in space.params.items():
            if isinstance(bounds, list):
                # Categorical
                params[name] = trial.suggest_categorical(name, bounds)
            elif isinstance(bounds, tuple) and len(bounds) == 3:
                low, high, step = bounds
                if step == 1:
                    params[name] = trial.suggest_int(name, int(low), int(high))
                elif step is None:
                    params[name] = trial.suggest_float(name, float(low), float(high))
                else:
                    params[name] = trial.suggest_float(name, float(low), float(high), step=float(step))
            else:
                continue

        try:
            strategy = strategy_class(**params)
            bt = Backtester(**self.backtester_cfg)
            result = bt.run(strategy, data)
            sharpe = result.metrics.sharpe

            # Penalise strategies with fewer than 10 trades — insufficient statistics
            if result.metrics.total_trades < 10:
                return -1.0

            return float(sharpe) if not pd.isna(sharpe) else -1.0
        except Exception as e:
            logger.debug("Trial failed: %s", e)
            return -1.0
