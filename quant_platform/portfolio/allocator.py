"""
Strategy-Level Capital Allocation Engine.

Distinct from portfolio/constructor.py (which allocates capital across ASSETS
within a single strategy). This allocator allocates capital across STRATEGIES
within a fund.

Inputs
──────
  A list of StrategyProfile dicts, each containing:
    strategy_id, name, sharpe, sortino, calmar, volatility, expected_return,
    max_drawdown, regime_suitability, alpha_confidence, alpha_stability,
    liquidity_score, current_weight

Supported allocation models
────────────────────────────
  equal_weight         : 1/N
  risk_parity          : weight ∝ 1/vol
  hrp                  : Hierarchical Risk Parity on strategy return correlations
  max_sharpe           : MVO maximising Sharpe ratio
  min_variance         : Minimise portfolio variance
  black_litterman      : Bayesian update using Sharpe as view strength
  confidence_weighted  : weight ∝ quality_score × alpha_confidence
  regime_weighted      : weight ∝ regime_suitability_score
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_MIN_WEIGHT   = 0.0
_MAX_WEIGHT   = 1.0
_RISK_FREE    = 0.05
_TRADING_DAYS = 252


class AllocationMethod(StrEnum):
    EQUAL_WEIGHT        = "equal_weight"
    RISK_PARITY         = "risk_parity"
    HRP                 = "hrp"
    MAX_SHARPE          = "max_sharpe"
    MIN_VARIANCE        = "min_variance"
    BLACK_LITTERMAN     = "black_litterman"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    REGIME_WEIGHTED     = "regime_weighted"


class ReallocationTrigger(StrEnum):
    DAILY     = "daily"
    WEEKLY    = "weekly"
    MONTHLY   = "monthly"
    THRESHOLD = "threshold"
    REGIME    = "regime"


# ── Input / output structures ─────────────────────────────────────────────────

@dataclass
class StrategyProfile:
    strategy_id: str
    name: str
    sharpe: float             = 0.0
    sortino: float            = 0.0
    calmar: float             = 0.0
    volatility: float         = 0.20    # annualised
    expected_return: float    = 0.0     # annualised
    max_drawdown: float       = 0.0     # positive float (0.15 = 15% drawdown)
    regime_suitability: float = 0.5     # 0–1 score for current regime
    alpha_confidence: float   = 0.5     # 0–1 quality/confidence score
    alpha_stability: float    = 0.5     # 0–1 stability across regimes
    liquidity_score: float    = 1.0     # 0–1 (1 = highly liquid)
    current_weight: float     = 0.0     # current portfolio fraction

    @classmethod
    def from_dict(cls, d: dict) -> "StrategyProfile":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class AllocationResult:
    method: AllocationMethod
    strategy_weights: dict[str, float]     # strategy_id → fraction
    capital_allocation: dict[str, float]   # strategy_id → $ amount
    total_capital: float
    expected_portfolio_return: float
    expected_portfolio_volatility: float
    expected_drawdown: float
    portfolio_sharpe: float
    metadata: dict = field(default_factory=dict)
    allocated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        return {
            "method": self.method.value,
            "strategy_weights": self.strategy_weights,
            "capital_allocation": self.capital_allocation,
            "total_capital": self.total_capital,
            "expected_portfolio_return": round(self.expected_portfolio_return, 4),
            "expected_portfolio_volatility": round(self.expected_portfolio_volatility, 4),
            "expected_drawdown": round(self.expected_drawdown, 4),
            "portfolio_sharpe": round(self.portfolio_sharpe, 3),
            "metadata": self.metadata,
            "allocated_at": self.allocated_at,
        }


# ── Allocator ─────────────────────────────────────────────────────────────────

class CapitalAllocator:
    """
    Strategy-level capital allocation engine.

    Usage
    ─────
    allocator = CapitalAllocator(method="risk_parity", total_capital=1_000_000)
    result = allocator.allocate(profiles, corr_matrix=corr)
    """

    def __init__(
        self,
        method: AllocationMethod | str = AllocationMethod.RISK_PARITY,
        total_capital: float = 1_000_000.0,
        max_weight: float = 0.40,
        min_weight: float = 0.02,
    ) -> None:
        self.method = AllocationMethod(method)
        self.total_capital = total_capital
        self.max_weight = max_weight
        self.min_weight = min_weight

    def allocate(
        self,
        profiles: list[StrategyProfile] | list[dict],
        corr_matrix: np.ndarray | None = None,
    ) -> AllocationResult:
        """
        Compute strategy weights using the configured method.

        Parameters
        ──────────
        profiles     : list of StrategyProfile (or dicts)
        corr_matrix  : N×N correlation matrix for strategy returns
                       (required for HRP, max_sharpe, min_variance, black_litterman)
        """
        profs: list[StrategyProfile] = [
            p if isinstance(p, StrategyProfile) else StrategyProfile.from_dict(p)
            for p in profiles
        ]
        if not profs:
            return self._empty_result()

        n = len(profs)
        ids = [p.strategy_id for p in profs]
        vols = np.array([max(p.volatility, 0.001) for p in profs])
        rets = np.array([p.expected_return for p in profs])
        sharpes = np.array([p.sharpe for p in profs])

        # Build covariance matrix — use corr × vol × vol^T
        if corr_matrix is not None and corr_matrix.shape == (n, n):
            cov = corr_matrix * np.outer(vols, vols)
        else:
            cov = np.diag(vols ** 2)

        # Dispatch
        dispatch = {
            AllocationMethod.EQUAL_WEIGHT:        lambda: self._equal_weight(n),
            AllocationMethod.RISK_PARITY:         lambda: self._risk_parity(vols),
            AllocationMethod.HRP:                 lambda: self._hrp(cov),
            AllocationMethod.MAX_SHARPE:          lambda: self._max_sharpe(rets, cov),
            AllocationMethod.MIN_VARIANCE:        lambda: self._min_variance(cov),
            AllocationMethod.BLACK_LITTERMAN:     lambda: self._black_litterman(rets, cov, sharpes),
            AllocationMethod.CONFIDENCE_WEIGHTED: lambda: self._confidence_weighted(profs),
            AllocationMethod.REGIME_WEIGHTED:     lambda: self._regime_weighted(profs),
        }

        try:
            raw_weights: np.ndarray = dispatch[self.method]()
        except Exception as e:
            logger.warning("Allocation method %s failed (%s), falling back to equal weight", self.method, e)
            raw_weights = self._equal_weight(n)

        raw_weights = self._apply_constraints(raw_weights)
        strategy_weights = dict(zip(ids, raw_weights.tolist()))
        capital_allocation = {sid: w * self.total_capital for sid, w in strategy_weights.items()}

        # Portfolio stats
        w = raw_weights
        port_ret = float(np.dot(w, rets))
        port_var = float(w @ cov @ w)
        port_vol = float(np.sqrt(max(port_var, 0)))
        port_sharpe = (port_ret - _RISK_FREE) / port_vol if port_vol > 1e-9 else 0.0
        exp_dd = float(np.dot(w, [p.max_drawdown for p in profs]))

        return AllocationResult(
            method=self.method,
            strategy_weights=strategy_weights,
            capital_allocation=capital_allocation,
            total_capital=self.total_capital,
            expected_portfolio_return=port_ret,
            expected_portfolio_volatility=port_vol,
            expected_drawdown=exp_dd,
            portfolio_sharpe=port_sharpe,
            metadata={"n_strategies": n, "method": self.method.value},
        )

    # ── Allocation models ─────────────────────────────────────────────────────

    def _equal_weight(self, n: int) -> np.ndarray:
        return np.ones(n) / n

    def _risk_parity(self, vols: np.ndarray) -> np.ndarray:
        inv_vol = 1.0 / np.maximum(vols, 1e-9)
        return inv_vol / inv_vol.sum()

    def _hrp(self, cov: np.ndarray) -> np.ndarray:
        n = cov.shape[0]
        if n < 2:
            return self._equal_weight(n)
        try:
            from scipy.cluster.hierarchy import linkage
            from scipy.spatial.distance import squareform
            corr = _cov_to_corr(cov)
            dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
            np.fill_diagonal(dist, 0)
            link = linkage(squareform(dist), method="single")
            order = _hrp_sort_order(link, n)
            w = _hrp_recursive_bisect(cov, order)
            return w
        except Exception as e:
            logger.debug("HRP failed: %s", e)
            return self._risk_parity(np.sqrt(np.diag(cov)))

    def _max_sharpe(self, rets: np.ndarray, cov: np.ndarray) -> np.ndarray:
        n = len(rets)
        if n < 2:
            return self._equal_weight(n)
        try:
            from scipy.optimize import minimize
            def neg_sharpe(w):
                p_ret = float(np.dot(w, rets))
                p_vol = float(np.sqrt(w @ cov @ w))
                return -((p_ret - _RISK_FREE) / p_vol) if p_vol > 1e-9 else 0.0
            w0 = np.ones(n) / n
            cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
            bounds = [(0, self.max_weight)] * n
            res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons)
            return np.array(res.x) if res.success else self._risk_parity(np.sqrt(np.diag(cov)))
        except Exception:
            return self._risk_parity(np.sqrt(np.diag(cov)))

    def _min_variance(self, cov: np.ndarray) -> np.ndarray:
        n = cov.shape[0]
        if n < 2:
            return self._equal_weight(n)
        try:
            from scipy.optimize import minimize
            def port_var(w): return float(w @ cov @ w)
            w0 = np.ones(n) / n
            cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
            bounds = [(0, self.max_weight)] * n
            res = minimize(port_var, w0, method="SLSQP", bounds=bounds, constraints=cons)
            return np.array(res.x) if res.success else self._risk_parity(np.sqrt(np.diag(cov)))
        except Exception:
            return self._risk_parity(np.sqrt(np.diag(cov)))

    def _black_litterman(
        self, rets: np.ndarray, cov: np.ndarray, sharpes: np.ndarray
    ) -> np.ndarray:
        n = len(rets)
        if n < 2:
            return self._equal_weight(n)
        try:
            # Equilibrium (market cap) weights proxy = risk-parity weights
            w_eq = self._risk_parity(np.sqrt(np.diag(cov)))
            lam = 2.5
            pi = lam * cov @ w_eq                          # equilibrium returns
            tau = 0.05

            # Views: P = identity, Q = Sharpe-scaled returns, Omega = diagonal uncertainty
            P = np.eye(n)
            Q = np.clip(sharpes / 10, -1, 1)              # view strength ∝ Sharpe
            omega = np.diag(np.diag(tau * cov))

            M = np.linalg.inv(
                np.linalg.inv(tau * cov) + P.T @ np.linalg.inv(omega) @ P
            )
            mu_bl = M @ (np.linalg.inv(tau * cov) @ pi + P.T @ np.linalg.inv(omega) @ Q)
            return self._max_sharpe(mu_bl, cov)
        except Exception:
            return self._max_sharpe(rets, cov)

    def _confidence_weighted(self, profs: list[StrategyProfile]) -> np.ndarray:
        scores = np.array([
            max(0, p.alpha_confidence * p.alpha_stability * max(p.sharpe, 0))
            for p in profs
        ])
        total = scores.sum()
        return scores / total if total > 1e-9 else self._equal_weight(len(profs))

    def _regime_weighted(self, profs: list[StrategyProfile]) -> np.ndarray:
        scores = np.array([max(0, p.regime_suitability * max(p.sharpe, 0)) for p in profs])
        total = scores.sum()
        return scores / total if total > 1e-9 else self._equal_weight(len(profs))

    # ── Constraints ───────────────────────────────────────────────────────────

    def _apply_constraints(self, w: np.ndarray) -> np.ndarray:
        w = np.clip(w, self.min_weight, self.max_weight)
        w = np.where(w < self.min_weight + 1e-9, 0, w)    # zero out near-zero
        total = w.sum()
        return w / total if total > 1e-9 else np.ones(len(w)) / len(w)

    def _empty_result(self) -> AllocationResult:
        return AllocationResult(
            method=self.method, strategy_weights={}, capital_allocation={},
            total_capital=self.total_capital, expected_portfolio_return=0,
            expected_portfolio_volatility=0, expected_drawdown=0, portfolio_sharpe=0,
        )


# ── HRP helpers ───────────────────────────────────────────────────────────────

def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.diag(cov))
    std = np.where(std < 1e-9, 1, std)
    return cov / np.outer(std, std)


def _hrp_sort_order(link: np.ndarray, n: int) -> list[int]:
    def _leaves(node: int) -> list[int]:
        if node < n:
            return [node]
        row = link[int(node - n)]
        return _leaves(int(row[0])) + _leaves(int(row[1]))
    return _leaves(int(2 * n - 2))


def _hrp_recursive_bisect(cov: np.ndarray, items: list[int]) -> np.ndarray:
    w = np.ones(cov.shape[0])
    _bisect(cov, items, w)
    return w / w.sum()


def _bisect(cov: np.ndarray, items: list[int], w: np.ndarray) -> None:
    if len(items) < 2:
        return
    mid = len(items) // 2
    left, right = items[:mid], items[mid:]
    alpha = 1 - _cluster_var(cov, left) / max(
        _cluster_var(cov, left) + _cluster_var(cov, right), 1e-9
    )
    for i in left:  w[i] *= alpha
    for i in right: w[i] *= (1 - alpha)
    _bisect(cov, left, w)
    _bisect(cov, right, w)


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    n = len(idx)
    inv_vol = 1.0 / np.maximum(np.sqrt(np.diag(sub)), 1e-9)
    w = inv_vol / inv_vol.sum()
    return float(w @ sub @ w)
