"""
Portfolio Construction Engine.

Methods
───────
  equal_weight    : 1/N allocation
  risk_parity     : Equal risk contribution (vol-weighted)
  volatility_target: Scale to target portfolio vol
  kelly           : f* = μ/σ² with fractional Kelly multiplier
  mvo             : Mean-Variance Optimisation (max Sharpe)
  hrp             : Hierarchical Risk Parity (Lopez de Prado)
  min_variance    : Minimum portfolio variance
  black_litterman : Bayesian return estimation + MVO

Rebalancing
───────────
  Compares current weights to target weights.
  Generates rebalancing trades only when drift > threshold.
  Schedules: daily | weekly | monthly | threshold
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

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
            "equal_weight":     self._equal_weight,
            "risk_parity":      self._risk_parity,
            "volatility_target": self._volatility_target,
            "kelly":            self._kelly,
            "mvo":              self._mvo,
            "hrp":              self._hrp,
            "min_variance":     self._min_variance,
            "black_litterman":  self._black_litterman,
            "max_sharpe":       self._mvo,    # alias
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

    # ── P4 New Methods ────────────────────────────────────────────────────────

    def _hrp(self, symbols, mu, cov) -> tuple[dict, dict]:
        """
        Hierarchical Risk Parity (Lopez de Prado, 2016).

        Steps:
          1. Compute correlation matrix from cov
          2. Hierarchical clustering (single linkage on distance = sqrt(0.5*(1-corr)))
          3. Quasi-diagonalise the covariance matrix
          4. Recursive bisection: allocate so each cluster has equal risk
        """
        n = len(symbols)
        if n < 2:
            return self._equal_weight(symbols, mu, cov)

        # 1. Distance matrix
        vols = np.sqrt(np.diag(cov)) + 1e-9
        corr = cov / np.outer(vols, vols)
        corr = np.clip(corr, -1, 1)
        dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0, None))
        dist_condensed = squareform(dist, checks=False)

        # 2. Hierarchical clustering
        link = linkage(dist_condensed, method="single")

        # 3. Quasi-diagonalisation (sort by leaf order)
        sorted_idx = _hrp_sort_order(link, n)
        sorted_syms = [symbols[i] for i in sorted_idx]
        cov_sorted = cov[np.ix_(sorted_idx, sorted_idx)]

        # 4. Recursive bisection
        w = _hrp_recursive_bisect(cov_sorted, list(range(n)))
        # Map back to original symbol order
        w_dict: dict[str, float] = {}
        for rank, sym in enumerate(sorted_syms):
            w_dict[sym] = float(w[rank])

        # Normalise
        total = sum(w_dict.values()) or 1.0
        w_dict = {s: v / total for s, v in w_dict.items()}

        vol = self._portfolio_vol(np.array([w_dict[s] for s in symbols]), cov)
        return w_dict, {"portfolio_vol": vol, "method": "hrp"}

    def _min_variance(self, symbols, mu, cov) -> tuple[dict, dict]:
        """Minimum variance portfolio via SLSQP."""
        n = len(symbols)
        w0 = np.ones(n) / n

        def _portfolio_variance(w):
            return float(w @ cov @ w)

        bounds = [(0.0, self.max_pos)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
        result = minimize(_portfolio_variance, w0, method="SLSQP",
                          bounds=bounds, constraints=cons,
                          options={"maxiter": 500})

        w_opt = np.clip(result.x, 0, None)
        total = w_opt.sum()
        if total > 1e-9:
            w_opt /= total

        weights = {sym: float(w) for sym, w in zip(symbols, w_opt)}
        vol = self._portfolio_vol(w_opt, cov)
        return weights, {
            "portfolio_vol": vol,
            "portfolio_variance": float(w_opt @ cov @ w_opt),
        }

    def _black_litterman(
        self,
        symbols: list[str],
        mu: np.ndarray,
        cov: np.ndarray,
        views: dict | None = None,
        tau: float = 0.05,
        risk_aversion: float = 2.5,
    ) -> tuple[dict, dict]:
        """
        Black-Litterman model.

        Combines equilibrium returns (from reverse-optimisation of market cap
        weights) with investor views using Bayesian updating.
        If no views are provided, uses historical returns as the prior.

        Parameters
        ----------
        views : dict with keys 'P' (view matrix), 'Q' (view returns), 'Omega' (view uncertainty)
        tau   : uncertainty scaling of the prior
        """
        n = len(symbols)

        # Market equilibrium weights (equal weight as proxy — no market cap data)
        w_eq = np.ones(n) / n
        # Implied equilibrium returns: π = λ * Σ * w
        pi = risk_aversion * cov @ w_eq

        if views is None:
            # No views: posterior = prior (equilibrium)
            mu_bl = pi
        else:
            try:
                P = np.array(views["P"])        # K × N view matrix
                Q = np.array(views["Q"])        # K view returns
                # View uncertainty: diagonal of (P Σ P^T * tau) by default
                Omega = np.array(views.get("Omega")) if "Omega" in views else \
                        np.diag(np.diag(tau * P @ cov @ P.T))

                # BL posterior mean
                prior_cov = tau * cov
                M_inv = np.linalg.inv(prior_cov)
                PtOmegaInv = P.T @ np.linalg.inv(Omega)
                mu_bl = np.linalg.inv(M_inv + PtOmegaInv @ P) @ (M_inv @ pi + PtOmegaInv @ Q)
            except Exception:
                mu_bl = pi      # fallback to equilibrium

        # Run MVO with BL returns
        def _neg_sharpe(w):
            ret = float(mu_bl @ w) * TRADING_DAYS
            vol = self._portfolio_vol(w, cov)
            return -(ret - 0.05) / vol if vol > 1e-9 else 0.0

        w0 = np.ones(n) / n
        bounds = [(0.0, self.max_pos)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
        result = minimize(_neg_sharpe, w0, method="SLSQP", bounds=bounds,
                          constraints=cons, options={"maxiter": 500})

        w_opt = np.clip(result.x, 0, None)
        total = w_opt.sum()
        if total > 1e-9:
            w_opt /= total

        weights = {sym: float(w) for sym, w in zip(symbols, w_opt)}
        vol = self._portfolio_vol(w_opt, cov)
        ret = float(mu_bl @ w_opt) * TRADING_DAYS
        return weights, {
            "portfolio_vol": vol,
            "expected_return": ret,
            "equilibrium_returns": {s: round(float(pi[i]), 6) for i, s in enumerate(symbols)},
            "bl_returns": {s: round(float(mu_bl[i]), 6) for i, s in enumerate(symbols)},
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


# ── HRP helpers (module-level) ────────────────────────────────────────────────

def _hrp_sort_order(link: np.ndarray, n: int) -> list[int]:
    """Extract leaf order from linkage matrix via in-order traversal."""
    # Build a dict of cluster → children
    children: dict[int, tuple[int, int]] = {}
    for i, row in enumerate(link):
        children[n + i] = (int(row[0]), int(row[1]))

    def _get_leaves(node: int) -> list[int]:
        if node < n:
            return [node]
        left, right = children[node]
        return _get_leaves(left) + _get_leaves(right)

    root = n + len(link) - 1
    return _get_leaves(root)


def _hrp_recursive_bisect(cov: np.ndarray, items: list[int]) -> np.ndarray:
    """Recursively bisect the sorted covariance matrix, allocating risk equally."""
    w = np.ones(len(items))
    _bisect(cov, items, w)
    return w


def _bisect(cov: np.ndarray, items: list[int], w: np.ndarray) -> None:
    if len(items) <= 1:
        return
    mid = len(items) // 2
    left, right = items[:mid], items[mid:]

    left_var  = _cluster_var(cov, left)
    right_var = _cluster_var(cov, right)
    total_var = left_var + right_var + 1e-12

    alpha = 1.0 - left_var / total_var    # weight going to LEFT cluster

    for i in left:
        w[i] *= alpha
    for i in right:
        w[i] *= (1.0 - alpha)

    _bisect(cov, left, w)
    _bisect(cov, right, w)


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    """Variance of an equal-weight sub-portfolio."""
    sub = cov[np.ix_(idx, idx)]
    n = len(idx)
    w = np.ones(n) / n
    return float(w @ sub @ w)
