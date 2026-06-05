"""
Portfolio Construction Engine.

Methods
───────
  equal_weight       : 1/N allocation across all positions
  risk_parity        : Each asset contributes equal risk (vol-weighted)
  volatility_target  : Scale weights so portfolio vol = target
  kelly              : f* = μ/σ² with fractional Kelly multiplier
  mvo                : Mean-Variance Optimisation (max Sharpe via SLSQP)

Rebalancing
───────────
  Compares current weights to target weights.
  Generates rebalancing trades only when drift > threshold.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


@dataclass
class Allocation:
    method: str
    weights: dict[str, float]    # symbol → fraction of portfolio
    metadata: dict               # method-specific output (sharpe, vol, etc.)

    def validate(self) -> None:
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Weights sum to {total:.4f}, expected 1.0")

    def top_positions(self, n: int = 5) -> list[tuple[str, float]]:
        return sorted(self.weights.items(), key=lambda x: -x[1])[:n]


@dataclass
class RebalanceTrade:
    symbol: str
    current_weight: float
    target_weight: float
    delta_weight: float
    direction: str               # 'buy' | 'sell' | 'hold'


class PortfolioConstructor:
    def __init__(self, config: dict) -> None:
        self.cfg = config.get("portfolio", {})
        self.method = self.cfg.get("method", "risk_parity")
        self.target_vol = self.cfg.get("target_volatility", 0.10)
        self.kelly_fraction = self.cfg.get("kelly_fraction", 0.25)
        self.max_pos = self.cfg.get("max_position_pct", 0.20)
        self.min_pos = self.cfg.get("min_position_pct", 0.02)
        self.rebalance_threshold = self.cfg.get("rebalance_threshold", 0.05)

    # ── Public API ────────────────────────────────────────────────────────────

    def allocate(
        self,
        symbols: list[str],
        returns: pd.DataFrame,               # symbol → daily return series
        expected_returns: dict[str, float] | None = None,
    ) -> Allocation:
        if len(symbols) == 0:
            raise ValueError("Empty universe")

        r = returns[symbols].dropna(how="all").fillna(0.0)
        mu = self._expected_returns(r, expected_returns)
        cov = self._covariance(r)

        method_fn = {
            "equal_weight": self._equal_weight,
            "risk_parity": self._risk_parity,
            "volatility_target": self._volatility_target,
            "kelly": self._kelly,
            "mvo": self._mvo,
        }

        fn = method_fn.get(self.method)
        if fn is None:
            raise ValueError(f"Unknown portfolio method: {self.method}")

        weights, meta = fn(symbols, mu, cov)
        weights = self._apply_constraints(weights)

        return Allocation(method=self.method, weights=weights, metadata=meta)

    def rebalance_trades(
        self,
        target: Allocation,
        current_weights: dict[str, float],
    ) -> list[RebalanceTrade]:
        trades: list[RebalanceTrade] = []
        all_symbols = set(target.weights) | set(current_weights)

        for sym in all_symbols:
            cur = current_weights.get(sym, 0.0)
            tgt = target.weights.get(sym, 0.0)
            delta = tgt - cur
            if abs(delta) < self.rebalance_threshold:
                direction = "hold"
            else:
                direction = "buy" if delta > 0 else "sell"
            trades.append(RebalanceTrade(
                symbol=sym, current_weight=cur,
                target_weight=tgt, delta_weight=delta,
                direction=direction,
            ))

        return [t for t in trades if t.direction != "hold"]

    # ── Allocation methods ────────────────────────────────────────────────────

    def _equal_weight(self, symbols, mu, cov) -> tuple[dict, dict]:
        n = len(symbols)
        w = {sym: 1.0 / n for sym in symbols}
        vol = self._portfolio_vol(np.array([w[s] for s in symbols]), cov)
        return w, {"portfolio_vol": vol}

    def _risk_parity(self, symbols, mu, cov) -> tuple[dict, dict]:
        n = len(symbols)
        # Initialise with inverse-vol weights (good approximation)
        vols = np.sqrt(np.diag(cov)) + 1e-9
        w0 = (1.0 / vols) / (1.0 / vols).sum()

        def _risk_budget_objective(w):
            w = np.abs(w)
            w /= w.sum()
            portfolio_var = w @ cov @ w
            marginal_risk = cov @ w
            risk_contrib = w * marginal_risk / (portfolio_var + 1e-12)
            target = np.ones(n) / n
            return float(np.sum((risk_contrib - target) ** 2))

        bounds = [(0.001, 1.0)] * n
        cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
        result = minimize(_risk_budget_objective, w0, method="SLSQP",
                          bounds=bounds, constraints=cons,
                          options={"maxiter": 1000, "ftol": 1e-12})

        w_opt = np.abs(result.x) / np.abs(result.x).sum()
        weights = {sym: float(w) for sym, w in zip(symbols, w_opt, strict=False)}
        vol = self._portfolio_vol(w_opt, cov)
        risk_contribs = {sym: float(rc) for sym, rc in zip(symbols,
                                                           w_opt * (cov @ w_opt) / (w_opt @ cov @ w_opt + 1e-12), strict=False)}
        return weights, {"portfolio_vol": vol, "risk_contributions": risk_contribs}

    def _volatility_target(self, symbols, mu, cov) -> tuple[dict, dict]:
        # Start from risk parity
        weights, meta = self._risk_parity(symbols, mu, cov)
        w_arr = np.array([weights[s] for s in symbols])
        current_vol = self._portfolio_vol(w_arr, cov)
        if current_vol > 1e-9:
            scale = self.target_vol / current_vol
            scale = min(scale, 1.0)   # long-only: no leverage beyond 1x
            w_arr = w_arr * scale
            # remainder goes to cash (zero weight here, handled by executor)
        weights = {sym: float(w) for sym, w in zip(symbols, w_arr, strict=False)}
        meta["scale_factor"] = float(scale) if current_vol > 1e-9 else 1.0
        meta["portfolio_vol"] = self._portfolio_vol(w_arr, cov)
        return weights, meta

    def _kelly(self, symbols, mu, cov) -> tuple[dict, dict]:
        # Full Kelly: f* = Σ⁻¹ μ (for each asset independently)
        # Fractional Kelly: multiply by self.kelly_fraction
        try:
            cov_inv = np.linalg.inv(cov + np.eye(len(symbols)) * 1e-6)
            kelly_weights = cov_inv @ mu
            kelly_weights = np.clip(kelly_weights, 0, None)  # long-only
            total = kelly_weights.sum()
            if total > 1e-9:
                kelly_weights /= total
            kelly_weights *= self.kelly_fraction  # fractional Kelly
        except np.linalg.LinAlgError:
            return self._equal_weight(symbols, mu, cov)

        weights = {sym: float(w) for sym, w in zip(symbols, kelly_weights, strict=False)}
        vol = self._portfolio_vol(kelly_weights, cov)
        return weights, {"portfolio_vol": vol, "kelly_fraction": self.kelly_fraction}

    def _mvo(self, symbols, mu, cov) -> tuple[dict, dict]:
        """Maximise Sharpe ratio via SLSQP."""
        n = len(symbols)
        w0 = np.ones(n) / n

        def _neg_sharpe(w):
            ret = float(mu @ w) * TRADING_DAYS
            vol = self._portfolio_vol(w, cov)
            if vol < 1e-9:
                return 0.0
            return -(ret - 0.05) / vol

        bounds = [(0.0, self.max_pos)] * n
        cons = [
            {"type": "eq", "fun": lambda w: w.sum() - 1.0},
        ]

        result = minimize(_neg_sharpe, w0, method="SLSQP", bounds=bounds,
                          constraints=cons, options={"maxiter": 500})

        w_opt = np.clip(result.x, 0, None)
        total = w_opt.sum()
        if total > 1e-9:
            w_opt /= total

        weights = {sym: float(w) for sym, w in zip(symbols, w_opt, strict=False)}
        vol = self._portfolio_vol(w_opt, cov)
        ret = float(mu @ w_opt) * TRADING_DAYS
        sharpe = (ret - 0.05) / vol if vol > 0 else 0.0

        return weights, {
            "portfolio_vol": vol,
            "expected_return": ret,
            "expected_sharpe": sharpe,
        }

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _apply_constraints(self, weights: dict[str, float]) -> dict[str, float]:
        w = {sym: max(self.min_pos, min(self.max_pos, v)) for sym, v in weights.items()}
        total = sum(w.values()) or 1.0
        return {sym: v / total for sym, v in w.items()}

    @staticmethod
    def _portfolio_vol(w: np.ndarray, cov: np.ndarray) -> float:
        return float(np.sqrt(w @ cov @ w) * np.sqrt(TRADING_DAYS))

    @staticmethod
    def _expected_returns(returns: pd.DataFrame,
                          override: dict[str, float] | None) -> np.ndarray:
        if override:
            return np.array([override.get(c, returns[c].mean()) for c in returns.columns])
        return returns.mean().values

    @staticmethod
    def _covariance(returns: pd.DataFrame) -> np.ndarray:
        cov = returns.cov().values * TRADING_DAYS
        cov += np.eye(cov.shape[0]) * 1e-6   # regularisation
        return cov
