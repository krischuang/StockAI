"""
Monte Carlo simulation via bootstrap resampling of trade returns.

Answers the key question: across 10,000 random orderings of the same
trade distribution, what is the distribution of outcomes?

Outputs:
  • Equity path percentiles (5th, 25th, 50th, 75th, 95th)
  • Probability of ending above starting capital
  • Probability of max drawdown breaching a given threshold
  • Expected Shortfall (average of worst 5% paths)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MonteCarloResult:
    n_simulations: int
    n_trades: int
    starting_capital: float

    # Terminal wealth statistics
    median_final: float
    pct_5_final: float
    pct_25_final: float
    pct_75_final: float
    pct_95_final: float
    prob_positive: float              # P(final > starting)
    expected_shortfall_5pct: float    # avg of worst 5% terminal values

    # Drawdown statistics
    median_max_dd: float
    pct_95_max_dd: float              # worst 95th percentile drawdown
    prob_dd_breach_15: float          # P(max_dd > 15%)
    prob_dd_breach_25: float          # P(max_dd > 25%)

    # Percentile paths (for plotting) — shape (n_pct, n_trades)
    path_percentiles: dict[str, list[float]]

    def to_dict(self) -> dict:
        return {
            "n_simulations": self.n_simulations,
            "n_trades": self.n_trades,
            "starting_capital": self.starting_capital,
            "terminal_wealth": {
                "median": round(self.median_final, 2),
                "pct_5": round(self.pct_5_final, 2),
                "pct_25": round(self.pct_25_final, 2),
                "pct_75": round(self.pct_75_final, 2),
                "pct_95": round(self.pct_95_final, 2),
                "prob_positive_pct": round(self.prob_positive * 100, 1),
                "expected_shortfall": round(self.expected_shortfall_5pct, 2),
            },
            "drawdown": {
                "median_max_dd_pct": round(self.median_max_dd * 100, 2),
                "pct_95_max_dd_pct": round(self.pct_95_max_dd * 100, 2),
                "prob_dd_gt_15pct": round(self.prob_dd_breach_15 * 100, 1),
                "prob_dd_gt_25pct": round(self.prob_dd_breach_25 * 100, 1),
            },
        }

    def print_summary(self) -> None:
        print("\n" + "=" * 55)
        print("  MONTE CARLO ANALYSIS")
        print("=" * 55)
        print(f"  Simulations       : {self.n_simulations:,}")
        print(f"  Trades per path   : {self.n_trades}")
        print(f"  Starting capital  : ${self.starting_capital:,.2f}")
        print("-" * 55)
        print("  TERMINAL WEALTH")
        print(f"    5th  pct        : ${self.pct_5_final:>12,.2f}")
        print(f"    25th pct        : ${self.pct_25_final:>12,.2f}")
        print(f"    Median          : ${self.median_final:>12,.2f}")
        print(f"    75th pct        : ${self.pct_75_final:>12,.2f}")
        print(f"    95th pct        : ${self.pct_95_final:>12,.2f}")
        print(f"    P(profit)       : {self.prob_positive*100:>11.1f}%")
        print(f"    Exp. Shortfall  : ${self.expected_shortfall_5pct:>12,.2f}")
        print("-" * 55)
        print("  DRAWDOWN RISK")
        print(f"    Median max DD   : {self.median_max_dd*100:>11.1f}%")
        print(f"    95th pct max DD : {self.pct_95_max_dd*100:>11.1f}%")
        print(f"    P(DD > 15%)     : {self.prob_dd_breach_15*100:>11.1f}%")
        print(f"    P(DD > 25%)     : {self.prob_dd_breach_25*100:>11.1f}%")
        print("=" * 55 + "\n")


class MonteCarloEngine:
    def __init__(
        self,
        n_simulations: int = 10_000,
        starting_capital: float = 100_000.0,
        rng_seed: int | None = 42,
    ) -> None:
        self.n_simulations = n_simulations
        self.starting_capital = starting_capital
        self.rng = np.random.default_rng(rng_seed)

    def run(self, trades: list[dict], n_forward_trades: int | None = None) -> MonteCarloResult:
        """
        Parameters
        ----------
        trades          : list of closed trade dicts with 'pnl' key
        n_forward_trades: number of trades per simulated path (default = len(trades))
        """
        pnls = np.array([t.get("pnl", 0.0) for t in trades if t.get("pnl") is not None])
        if len(pnls) < 5:
            raise ValueError("Need at least 5 closed trades for Monte Carlo")

        n_trades = n_forward_trades or len(pnls)

        # Bootstrap: sample with replacement
        # Shape: (n_simulations, n_trades)
        samples = self.rng.choice(pnls, size=(self.n_simulations, n_trades), replace=True)

        # Build equity paths
        # Shape: (n_simulations, n_trades + 1)
        equity_paths = np.empty((self.n_simulations, n_trades + 1))
        equity_paths[:, 0] = self.starting_capital
        equity_paths[:, 1:] = self.starting_capital + np.cumsum(samples, axis=1)

        # Clip equity at zero (ruin)
        equity_paths = np.maximum(equity_paths, 0.0)

        # Terminal wealth
        terminal = equity_paths[:, -1]

        # Max drawdown per path
        peak = np.maximum.accumulate(equity_paths, axis=1)
        dd = np.where(peak > 0, (equity_paths - peak) / peak, 0.0)
        max_dd_per_path = np.abs(dd.min(axis=1))

        # Percentile paths for visualisation (sample 1 path per percentile)
        pct_levels = [5, 25, 50, 75, 95]
        pct_terminals = np.percentile(terminal, pct_levels)
        path_percentiles: dict[str, list[float]] = {}
        for level, target in zip(pct_levels, pct_terminals):
            idx = int(np.argmin(np.abs(terminal - target)))
            path_percentiles[f"p{level}"] = equity_paths[idx].tolist()

        # Expected Shortfall (bottom 5%)
        worst_5pct_idx = terminal <= np.percentile(terminal, 5)
        es = float(terminal[worst_5pct_idx].mean())

        return MonteCarloResult(
            n_simulations=self.n_simulations,
            n_trades=n_trades,
            starting_capital=self.starting_capital,
            median_final=float(np.median(terminal)),
            pct_5_final=float(np.percentile(terminal, 5)),
            pct_25_final=float(np.percentile(terminal, 25)),
            pct_75_final=float(np.percentile(terminal, 75)),
            pct_95_final=float(np.percentile(terminal, 95)),
            prob_positive=float((terminal > self.starting_capital).mean()),
            expected_shortfall_5pct=es,
            median_max_dd=float(np.median(max_dd_per_path)),
            pct_95_max_dd=float(np.percentile(max_dd_per_path, 95)),
            prob_dd_breach_15=float((max_dd_per_path > 0.15).mean()),
            prob_dd_breach_25=float((max_dd_per_path > 0.25).mean()),
            path_percentiles=path_percentiles,
        )
