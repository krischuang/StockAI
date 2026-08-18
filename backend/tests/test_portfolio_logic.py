"""
Unit tests for portfolio research logic.

Run with:  pip install pytest && pytest tests/ -v
"""

import math

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers — inline re-implementations of the functions under test so we don't
# need to import FastAPI (which starts a DB connection on import).
# ---------------------------------------------------------------------------

def _pw_equal_weight(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    syms = [c for c in window.columns if window[c].notna().any()]
    n = len(syms)
    return {s: 1.0 / n for s in syms} if n else {}


def _pw_risk_parity(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    max_wt = float(cfg.get("max_weight", 0.5))
    min_wt = float(cfg.get("min_weight", 0.02))
    syms = [c for c in window.columns if window[c].notna().any()]
    n = len(syms)
    if n == 0:
        return {}
    if len(window) < 5:
        return {s: 1.0 / n for s in syms}
    rets = window[syms].pct_change().dropna()
    vols = rets.std() + 1e-9
    inv_v = 1.0 / vols
    w_arr = (inv_v / inv_v.sum()).values.copy()
    for _ in range(20):
        w_arr = np.clip(w_arr, min_wt, max_wt)
        total = w_arr.sum()
        if total < 1e-12:
            w_arr = np.full(n, 1.0 / n)
            break
        w_arr /= total
        if np.all(w_arr >= min_wt - 1e-9) and np.all(w_arr <= max_wt + 1e-9):
            break
    return {s: float(w) for s, w in zip(syms, w_arr, strict=False)}


def _pw_momentum_rotation(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    top_n     = int(cfg.get("top_n", 3))
    risk_off  = bool(cfg.get("risk_off", False))
    defensive = str(cfg.get("defensive", "")).upper() or None
    syms = [c for c in window.columns if window[c].notna().any()]
    if len(window) < 2:
        return _pw_equal_weight(window, cfg)
    first = window.ffill().bfill().iloc[0]
    last  = window.ffill().bfill().iloc[-1]
    ret   = {s: float(last[s] / first[s]) - 1.0 if first[s] > 0 else -1.0 for s in syms}
    rank_pool = [s for s in syms if s != defensive]
    ranked    = sorted(rank_pool, key=lambda s: ret.get(s, -999), reverse=True)
    selected  = ranked[:top_n]
    if risk_off:
        selected = [s for s in selected if ret.get(s, -1) > 0]
        if not selected:
            selected = [defensive] if (defensive and defensive in syms) else []
    if not selected:
        return {s: 0.0 for s in syms}
    n = len(selected)
    return {s: 1.0 / n if s in selected else 0.0 for s in syms}


def _pw_dual_momentum(window: pd.DataFrame, cfg: dict) -> dict[str, float]:
    top_n     = int(cfg.get("top_n", 1))
    defensive = str(cfg.get("defensive", "TLT")).upper()
    syms = [c for c in window.columns if window[c].notna().any()]
    if len(window) < 2:
        return {s: 1.0 / len(syms) for s in syms}
    first = window.ffill().bfill().iloc[0]
    last  = window.ffill().bfill().iloc[-1]
    ret   = {s: float(last[s] / first[s]) - 1.0 if first[s] > 0 else -1.0 for s in syms}
    rank_pool = [s for s in syms if s != defensive]
    ranked    = sorted(rank_pool, key=lambda s: ret.get(s, -999), reverse=True)
    selected  = ranked[:top_n]
    selected  = [s for s in selected if ret.get(s, -1) > 0]
    if not selected:
        if defensive in syms:
            return {s: 1.0 if s == defensive else 0.0 for s in syms}
        return {s: 0.0 for s in syms}
    n = len(selected)
    return {s: 1.0 / n if s in selected else 0.0 for s in syms}


def _pt_rebal_idx(index: pd.DatetimeIndex, freq: str) -> list[int]:
    positions: list[int] = []
    last_mo, last_qtr = -1, -1
    for i, dt in enumerate(index):
        mo  = dt.month
        qtr = (mo - 1) // 3
        if freq == "monthly" and mo != last_mo:
            positions.append(i)
            last_mo = mo
        elif freq == "quarterly" and qtr != last_qtr:
            positions.append(i)
            last_qtr = qtr
    return positions


def _pt_load_prices_mock(
    data: dict[str, list[float]],
    dates: list[str],
) -> pd.DataFrame:
    """Build a prices DataFrame from plain lists (no yfinance)."""
    idx = pd.to_datetime(dates)
    df  = pd.DataFrame(data, index=idx)
    df  = df.ffill(limit=5)
    return df


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def four_sym_prices() -> pd.DataFrame:
    """100-day price matrix: A trending up, B flat, C trending down, D defensive."""
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    np.random.seed(0)
    a = 100 * np.cumprod(1 + np.random.normal(0.001, 0.01, 100))
    b = np.full(100, 100.0)
    c = 100 * np.cumprod(1 + np.random.normal(-0.001, 0.01, 100))
    d = np.full(100, 50.0)  # defensive — nearly flat
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=dates)


@pytest.fixture()
def three_sym_prices_with_nan() -> pd.DataFrame:
    """Prices with a gap of NaN rows in the middle of one series."""
    dates = pd.date_range("2023-01-01", periods=60, freq="B")
    a = np.linspace(100, 120, 60)
    b = np.linspace(100, 110, 60)
    c = np.linspace(100, 90, 60)
    df = pd.DataFrame({"A": a, "B": b, "C": c}, index=dates)
    df.loc[df.index[20:25], "C"] = np.nan  # 5-day gap
    return df


# ---------------------------------------------------------------------------
# Tests — momentum ranking
# ---------------------------------------------------------------------------

class TestMomentumRotation:
    def test_ranks_correctly(self, four_sym_prices: pd.DataFrame) -> None:
        cfg = {"top_n": 1, "risk_off": False}
        w = _pw_momentum_rotation(four_sym_prices, cfg)
        # A is trending up — should be selected
        assert w["A"] == pytest.approx(1.0, abs=0.01)
        assert w["C"] == pytest.approx(0.0, abs=0.01)

    def test_top_n_equal_weight(self, four_sym_prices: pd.DataFrame) -> None:
        cfg = {"top_n": 2, "risk_off": False}
        w = _pw_momentum_rotation(four_sym_prices, cfg)
        selected = [s for s, v in w.items() if v > 0]
        assert len(selected) == 2
        for s in selected:
            assert w[s] == pytest.approx(0.5, abs=0.01)

    def test_risk_off_drops_negative_momentum(self, four_sym_prices: pd.DataFrame) -> None:
        # All symbols have random drift — construct a case where top-2 have negative ret
        dates = pd.date_range("2023-01-01", periods=20, freq="B")
        prices = pd.DataFrame({
            "A": np.linspace(110, 90, 20),  # declining
            "B": np.linspace(100, 80, 20),  # declining
            "C": np.linspace(100, 110, 20), # rising  — also defensive
        }, index=dates)
        cfg = {"top_n": 2, "risk_off": True, "defensive": "C"}
        w = _pw_momentum_rotation(prices, cfg)
        # All top-2 (A, B) have negative momentum → should fall back to defensive
        assert w.get("C", 0.0) == pytest.approx(1.0, abs=0.01)

    def test_weights_sum_to_one_or_zero(self, four_sym_prices: pd.DataFrame) -> None:
        for top_n in [1, 2, 3]:
            cfg = {"top_n": top_n, "risk_off": False}
            w = _pw_momentum_rotation(four_sym_prices, cfg)
            total = sum(w.values())
            assert total == pytest.approx(1.0, abs=0.01) or total == pytest.approx(0.0, abs=0.01)

    def test_excludes_defensive_from_ranking(self) -> None:
        dates = pd.date_range("2023-01-01", periods=20, freq="B")
        prices = pd.DataFrame({
            "SPY": np.linspace(100, 120, 20),
            "QQQ": np.linspace(100, 118, 20),
            "TLT": np.linspace(100, 119, 20),  # TLT has second-best return
        }, index=dates)
        cfg = {"top_n": 1, "risk_off": False, "defensive": "TLT"}
        w = _pw_momentum_rotation(prices, cfg)
        # TLT excluded from ranking → SPY should win
        assert w["SPY"] == pytest.approx(1.0, abs=0.01)
        assert w["TLT"] == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------------------
# Tests — risk parity
# ---------------------------------------------------------------------------

class TestRiskParity:
    def test_weights_sum_to_one(self, four_sym_prices: pd.DataFrame) -> None:
        w = _pw_risk_parity(four_sym_prices, {"max_weight": 0.5, "min_weight": 0.02})
        assert sum(w.values()) == pytest.approx(1.0, abs=0.001)

    def test_max_weight_respected(self) -> None:
        # Use 4 assets with distinct, non-zero volatilities to avoid degenerate constraint infeasibility
        dates = pd.date_range("2023-01-01", periods=60, freq="B")
        np.random.seed(7)
        df = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0, 0.015, 60)),
            "B": 100 * np.cumprod(1 + np.random.normal(0, 0.010, 60)),
            "C": 100 * np.cumprod(1 + np.random.normal(0, 0.025, 60)),
            "D": 100 * np.cumprod(1 + np.random.normal(0, 0.005, 60)),
        }, index=dates)
        w = _pw_risk_parity(df, {"max_weight": 0.4, "min_weight": 0.02})
        for v in w.values():
            assert v <= 0.40 + 1e-6

    def test_min_weight_respected(self) -> None:
        dates = pd.date_range("2023-01-01", periods=60, freq="B")
        np.random.seed(8)
        df = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0, 0.015, 60)),
            "B": 100 * np.cumprod(1 + np.random.normal(0, 0.010, 60)),
            "C": 100 * np.cumprod(1 + np.random.normal(0, 0.025, 60)),
            "D": 100 * np.cumprod(1 + np.random.normal(0, 0.008, 60)),
        }, index=dates)
        w = _pw_risk_parity(df, {"max_weight": 0.5, "min_weight": 0.10})
        for v in w.values():
            assert v >= 0.10 - 1e-6

    def test_low_vol_gets_higher_weight(self) -> None:
        dates = pd.date_range("2023-01-01", periods=50, freq="B")
        np.random.seed(1)
        low_vol  = 100 * np.cumprod(1 + np.random.normal(0, 0.003, 50))
        high_vol = 100 * np.cumprod(1 + np.random.normal(0, 0.030, 50))
        df = pd.DataFrame({"LV": low_vol, "HV": high_vol}, index=dates)
        w = _pw_risk_parity(df, {"max_weight": 0.9, "min_weight": 0.01})
        assert w["LV"] > w["HV"]

    def test_equal_weight_fallback_short_window(self) -> None:
        dates = pd.date_range("2023-01-01", periods=3, freq="B")
        df = pd.DataFrame({"A": [100, 101, 102], "B": [100, 99, 98]}, index=dates)
        w = _pw_risk_parity(df, {"max_weight": 0.5, "min_weight": 0.02})
        # < 5 rows → fallback to equal weight
        assert w["A"] == pytest.approx(0.5, abs=0.01)
        assert w["B"] == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------------------
# Tests — dual momentum
# ---------------------------------------------------------------------------

class TestDualMomentum:
    def test_positive_momentum_asset_selected(self) -> None:
        dates = pd.date_range("2023-01-01", periods=30, freq="B")
        prices = pd.DataFrame({
            "SPY": np.linspace(100, 120, 30),
            "QQQ": np.linspace(100, 105, 30),
            "TLT": np.linspace(100, 101, 30),
        }, index=dates)
        cfg = {"top_n": 1, "defensive": "TLT"}
        w = _pw_dual_momentum(prices, cfg)
        assert w["SPY"] == pytest.approx(1.0, abs=0.01)

    def test_falls_back_to_defensive_all_negative(self) -> None:
        dates = pd.date_range("2023-01-01", periods=30, freq="B")
        prices = pd.DataFrame({
            "SPY": np.linspace(120, 100, 30),
            "QQQ": np.linspace(115, 95, 30),
            "TLT": np.linspace(100, 101, 30),
        }, index=dates)
        cfg = {"top_n": 1, "defensive": "TLT"}
        w = _pw_dual_momentum(prices, cfg)
        assert w["TLT"] == pytest.approx(1.0, abs=0.01)
        assert w["SPY"] == pytest.approx(0.0, abs=0.01)

    def test_weights_sum_to_one(self) -> None:
        dates = pd.date_range("2023-01-01", periods=30, freq="B")
        prices = pd.DataFrame({
            "A": np.linspace(100, 120, 30),
            "B": np.linspace(100, 115, 30),
            "TLT": np.linspace(100, 101, 30),
        }, index=dates)
        cfg = {"top_n": 1, "defensive": "TLT"}
        w = _pw_dual_momentum(prices, cfg)
        assert sum(w.values()) == pytest.approx(1.0, abs=0.001)


# ---------------------------------------------------------------------------
# Tests — rebalancing schedule
# ---------------------------------------------------------------------------

class TestRebalancingSchedule:
    def test_monthly_fires_once_per_month(self) -> None:
        idx = pd.date_range("2022-01-01", periods=250, freq="B")
        rebal = _pt_rebal_idx(idx, "monthly")
        # Each unique (year, month) pair should appear exactly once
        months = [(idx[i].year, idx[i].month) for i in rebal]
        assert len(months) == len(set(months))

    def test_quarterly_fires_four_times_per_year(self) -> None:
        idx = pd.date_range("2022-01-01", periods=260, freq="B")  # ~1 year
        rebal = _pt_rebal_idx(idx, "quarterly")
        # Roughly 4 rebalances per year
        assert 3 <= len(rebal) <= 5

    def test_quarterly_is_subset_of_monthly(self) -> None:
        idx     = pd.date_range("2022-01-01", periods=260, freq="B")
        monthly = set(_pt_rebal_idx(idx, "monthly"))
        qtrly   = set(_pt_rebal_idx(idx, "quarterly"))
        assert qtrly.issubset(monthly)

    def test_first_rebalance_is_day_zero(self) -> None:
        idx   = pd.date_range("2023-01-01", periods=30, freq="B")
        rebal = _pt_rebal_idx(idx, "monthly")
        assert rebal[0] == 0


# ---------------------------------------------------------------------------
# Tests — missing price data handling
# ---------------------------------------------------------------------------

class TestMissingDataHandling:
    def test_equal_weight_ignores_all_nan_column(self) -> None:
        dates = pd.date_range("2023-01-01", periods=20, freq="B")
        df = pd.DataFrame({
            "A": np.linspace(100, 120, 20),
            "B": np.full(20, np.nan),  # entirely missing
        }, index=dates)
        w = _pw_equal_weight(df, {})
        # B has no non-NaN values → only A should be weighted
        assert w["A"] == pytest.approx(1.0, abs=0.01)
        assert w.get("B", 0.0) == pytest.approx(0.0, abs=0.01)

    def test_risk_parity_handles_gap(self, three_sym_prices_with_nan: pd.DataFrame) -> None:
        # After ffill the 5-day gap in C, risk parity should still work
        w = _pw_risk_parity(three_sym_prices_with_nan, {"max_weight": 0.9, "min_weight": 0.01})
        assert sum(w.values()) == pytest.approx(1.0, abs=0.001)
        for v in w.values():
            assert 0.0 <= v <= 1.0 + 1e-9

    def test_momentum_uses_ffill_values(self) -> None:
        dates = pd.date_range("2023-01-01", periods=30, freq="B")
        prices = pd.DataFrame({
            "A": np.linspace(100, 130, 30),
            "B": np.where(np.arange(30) < 5, np.nan, np.linspace(100, 90, 30)),
        }, index=dates)
        prices = prices.ffill(limit=5)
        cfg = {"top_n": 1, "risk_off": False}
        w = _pw_momentum_rotation(prices, cfg)
        # A has positive momentum; B declining — A should win
        assert w["A"] == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------------------
# Tests — volatility targeting scale cap
# ---------------------------------------------------------------------------

class TestVolatilityTargeting:
    def test_scale_capped_at_one(self) -> None:
        """If realized vol < target, scale must not exceed 1.0 (no leverage)."""
        target_vol = 0.15
        dates = pd.date_range("2023-01-01", periods=50, freq="B")
        np.random.seed(2)
        # Very low volatility series
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0, 0.001, 50)),
            "B": 100 * np.cumprod(1 + np.random.normal(0, 0.001, 50)),
        }, index=dates)
        rets = prices.pct_change().dropna()
        eq_w = np.array([0.5, 0.5])
        port_rets = rets @ eq_w
        realized_vol = float(port_rets.std() * math.sqrt(252))
        # realized_vol << target_vol → raw scale > 1
        raw_scale = target_vol / realized_vol
        assert raw_scale > 1.0
        # Capped scale must be <= 1.0
        capped = min(1.0, raw_scale)
        assert capped == pytest.approx(1.0, abs=1e-9)

    def test_scale_reduces_exposure_high_vol(self) -> None:
        """High realized vol → scale < 1 → actual exposure reduced."""
        target_vol = 0.10
        dates = pd.date_range("2023-01-01", periods=50, freq="B")
        np.random.seed(3)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0, 0.04, 50)),  # ~60% annualized vol
            "B": 100 * np.cumprod(1 + np.random.normal(0, 0.03, 50)),
        }, index=dates)
        rets = prices.pct_change().dropna()
        eq_w = np.array([0.5, 0.5])
        port_rets = rets @ eq_w
        realized_vol = float(port_rets.std() * math.sqrt(252))
        scale = min(1.0, target_vol / realized_vol)
        assert scale < 1.0

    def test_weighted_exposure_sums_correctly(self) -> None:
        """After vol-target scaling, total allocation ≤ 1.0."""
        raw_weights = {"A": 0.6, "B": 0.4}
        scale = 0.7
        scaled = {s: w * scale for s, w in raw_weights.items()}
        assert sum(scaled.values()) == pytest.approx(0.7, abs=1e-9)
        assert all(v <= 1.0 for v in scaled.values())
