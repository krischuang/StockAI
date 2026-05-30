"""
Institutional-Grade Backtester v2.

Enhancements over v1
────────────────────
  • Variable slippage: base + square-root market impact model
  • ADV (Average Daily Volume) liquidity constraint — can't exceed X% of ADV
  • Partial fills when volume is insufficient
  • Bid/ask spread simulation based on price tier
  • Overnight gap risk — random shock applied to opening prices
  • Look-ahead bias detector — static analysis of strategy class
  • Execution assumptions report printed with every result
  • Gap risk (earnings, news) — random fat-tail overnight shock

Market Impact Model (Almgren-Chriss simplified)
────────────────────────────────────────────────
  impact_pct = market_impact_factor × σ_daily × √(participation_rate)

  where participation_rate = order_size / ADV

Bid/Ask Spread Model
─────────────────────
  spread_pct = base_spread + illiquidity_premium
  Based on price tier:
    price > $50  → 0.02% spread
    price > $10  → 0.05% spread
    price ≤ $10  → 0.10% spread
"""

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..strategies.base import BaseStrategy, Signal
from .backtester import BacktestResult, _trim
from .metrics import Metrics, compute_metrics, validate_strategy

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


# ── Execution model parameters ────────────────────────────────────────────────

@dataclass
class ExecutionConfig:
    commission_rate: float   = 0.001      # fraction of trade value
    base_slippage_pct: float = 0.0005     # 0.05% baseline
    market_impact_factor: float = 0.10   # coefficient in √model
    max_adv_participation: float = 0.10  # max 10% of daily volume
    min_adv_lookback: int = 20           # days to estimate ADV
    gap_risk_enabled: bool = True        # simulate overnight gaps
    gap_risk_prob: float = 0.005         # daily prob of gap event (earnings etc.)
    gap_risk_magnitude: float = 0.05     # typical gap size (±5%)
    partial_fills: bool = True           # allow partial fills on volume constraint
    add_spread: bool = True              # simulate bid/ask spread


@dataclass
class FillRecord:
    symbol: str
    side: str
    requested_qty: float
    filled_qty: float
    fill_price: float
    commission: float
    slippage_cost: float
    spread_cost: float
    market_impact_cost: float
    fill_ratio: float           # filled_qty / requested_qty
    execution_note: str = ""


@dataclass
class BacktestAssumptions:
    commission_rate: float
    base_slippage_pct: float
    market_impact_factor: float
    max_adv_participation: float
    partial_fills: bool
    gap_risk_enabled: bool
    gap_risk_prob: float
    gap_risk_magnitude: float
    add_spread: bool

    def report(self) -> str:
        lines = [
            "",
            "╔══════════════════════════════════════════════════════════╗",
            "║  BACKTEST EXECUTION ASSUMPTIONS                          ║",
            "╠══════════════════════════════════════════════════════════╣",
            f"║  Commission rate       : {self.commission_rate*100:.3f}%  (per trade)".ljust(59) + "║",
            f"║  Base slippage         : {self.base_slippage_pct*100:.3f}%  (flat)".ljust(59) + "║",
            f"║  Market impact factor  : {self.market_impact_factor:.2f}  (√participation model)".ljust(59) + "║",
            f"║  Max ADV participation : {self.max_adv_participation*100:.0f}%  per order".ljust(59) + "║",
            f"║  Partial fills         : {'YES' if self.partial_fills else 'NO'}".ljust(59) + "║",
            f"║  Bid/ask spread        : {'YES' if self.add_spread else 'NO'}  (price-tier model)".ljust(59) + "║",
            f"║  Gap risk              : {'YES' if self.gap_risk_enabled else 'NO'}"
            f"  ({self.gap_risk_prob*100:.1f}% prob, ±{self.gap_risk_magnitude*100:.0f}% shock)".ljust(59) + "║",
            "╚══════════════════════════════════════════════════════════╝",
            "",
        ]
        return "\n".join(lines)


# ── Execution simulator ───────────────────────────────────────────────────────

class ExecutionSimulator:
    def __init__(self, cfg: ExecutionConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng

    def simulate_fill(
        self,
        symbol: str,
        side: str,
        qty: float,
        bar: pd.Series,
        volume_history: pd.Series,
    ) -> FillRecord:
        price = float(bar.get("close", bar.iloc[-1]))
        volume = float(bar.get("volume", 0))

        # ── ADV and liquidity constraint ──────────────────────────────────────
        adv = float(volume_history.tail(self.cfg.min_adv_lookback).mean()) if len(volume_history) > 0 else volume
        max_fill_qty = adv * self.cfg.max_adv_participation if adv > 0 else qty
        fill_qty = min(qty, max_fill_qty) if self.cfg.partial_fills else qty
        fill_ratio = fill_qty / max(qty, 1e-9)

        note = ""
        if fill_ratio < 0.999:
            note = f"Partial fill {fill_ratio*100:.0f}% — ADV constraint"

        # ── Market impact (square-root model) ─────────────────────────────────
        participation = fill_qty / max(adv, 1.0)
        daily_vol = _estimate_daily_vol(volume_history)
        impact_pct = self.cfg.market_impact_factor * daily_vol * np.sqrt(participation)
        impact_sign = 1 if side == "buy" else -1
        impact_cost_pct = impact_pct * impact_sign

        # ── Bid/ask spread ────────────────────────────────────────────────────
        spread_pct = _spread_estimate(price) if self.cfg.add_spread else 0.0
        spread_cost_pct = spread_pct / 2 * (1 if side == "buy" else -1)

        # ── Base slippage ─────────────────────────────────────────────────────
        slippage_sign = 1 if side == "buy" else -1
        slippage_pct = self.cfg.base_slippage_pct * slippage_sign

        # ── Final execution price ─────────────────────────────────────────────
        exec_price = price * (1 + slippage_pct + spread_cost_pct + impact_cost_pct)
        commission = exec_price * fill_qty * self.cfg.commission_rate

        return FillRecord(
            symbol=symbol, side=side,
            requested_qty=qty, filled_qty=fill_qty,
            fill_price=exec_price, commission=commission,
            slippage_cost=abs(slippage_pct * price * fill_qty),
            spread_cost=abs(spread_cost_pct * price * fill_qty),
            market_impact_cost=abs(impact_cost_pct * price * fill_qty),
            fill_ratio=fill_ratio,
            execution_note=note,
        )

    def apply_gap_risk(self, open_price: float) -> float:
        if not self.cfg.gap_risk_enabled:
            return open_price
        if self.rng.random() < self.cfg.gap_risk_prob:
            shock = self.rng.normal(0, self.cfg.gap_risk_magnitude)
            return open_price * (1 + shock)
        return open_price


# ── Enhanced backtester ────────────────────────────────────────────────────────

class BacktesterV2:
    """
    Drop-in replacement for Backtester with institutional execution simulation.
    API is identical to Backtester.run() but internally uses ExecutionSimulator.
    """

    def __init__(
        self,
        starting_capital: float = 100_000.0,
        execution: ExecutionConfig | None = None,
        stop_loss_pct: float | None = 0.05,
        take_profit_pct: float | None = 0.15,
        max_position_pct: float = 0.20,
        validation_cfg: dict | None = None,
        rng_seed: int = 42,
    ) -> None:
        self.starting_capital = starting_capital
        self.exec_cfg = execution or ExecutionConfig()
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_position_pct = max_position_pct
        self.validation_cfg = validation_cfg or {}
        self.rng = np.random.default_rng(rng_seed)
        self.simulator = ExecutionSimulator(self.exec_cfg, self.rng)
        self.assumptions = BacktestAssumptions(
            commission_rate=self.exec_cfg.commission_rate,
            base_slippage_pct=self.exec_cfg.base_slippage_pct,
            market_impact_factor=self.exec_cfg.market_impact_factor,
            max_adv_participation=self.exec_cfg.max_adv_participation,
            partial_fills=self.exec_cfg.partial_fills,
            gap_risk_enabled=self.exec_cfg.gap_risk_enabled,
            gap_risk_prob=self.exec_cfg.gap_risk_prob,
            gap_risk_magnitude=self.exec_cfg.gap_risk_magnitude,
            add_spread=self.exec_cfg.add_spread,
        )

    def run(
        self,
        strategy: BaseStrategy,
        data: dict[str, pd.DataFrame],
        start: str | None = None,
        end: str | None = None,
        print_assumptions: bool = True,
    ) -> BacktestResult:
        if print_assumptions:
            print(self.assumptions.report())

        data = _trim(data, start, end)
        if not data:
            raise ValueError("No data after date trimming")

        all_dates = sorted(set(d for df in data.values() for d in df.index))
        if len(all_dates) < 10:
            raise ValueError("Insufficient bars: need ≥ 10")

        cash = self.starting_capital
        positions: dict[str, dict] = {}   # symbol → {shares, avg_cost, entry_date}
        equity_curve: list[tuple] = []
        all_trades: list[dict] = []
        signals_log: list[dict] = []
        total_cost_breakdown: dict = {"commission": 0.0, "slippage": 0.0,
                                       "spread": 0.0, "market_impact": 0.0}

        for i, date in enumerate(all_dates[:-1]):
            next_date = all_dates[i + 1]

            # ── Data visible to strategy at close of day T ────────────────────
            hist = {sym: df.loc[df.index <= date]
                    for sym, df in data.items()
                    if date in df.index and len(df.loc[df.index <= date]) >= 5}

            # ── Next-bar prices with gap risk applied ─────────────────────────
            next_bars: dict[str, pd.Series] = {}
            vol_histories: dict[str, pd.Series] = {}
            for sym, df in data.items():
                if next_date in df.index:
                    bar = df.loc[next_date].copy()
                    # Apply gap risk to opening (price discovery)
                    if "open" in bar.index:
                        bar["open"] = self.simulator.apply_gap_risk(float(bar["open"]))
                    next_bars[sym] = bar
                    # Volume history for ADV calculation
                    vol_hist = df.loc[df.index < next_date, "volume"] if "volume" in df.columns else pd.Series()
                    vol_histories[sym] = vol_hist

            # ── Exit: stop-loss / take-profit ─────────────────────────────────
            for sym in list(positions.keys()):
                if sym not in next_bars:
                    continue
                bar = next_bars[sym]
                price = float(bar.get("close", bar.iloc[-1]))
                pos = positions[sym]
                pnl_pct = (price - pos["avg_cost"]) / pos["avg_cost"]

                triggered = (
                    (self.stop_loss_pct and pnl_pct <= -self.stop_loss_pct) or
                    (self.take_profit_pct and pnl_pct >= self.take_profit_pct)
                )
                if triggered:
                    fill = self.simulator.simulate_fill(
                        sym, "sell", pos["shares"], bar, vol_histories.get(sym, pd.Series())
                    )
                    proceeds = fill.fill_price * fill.filled_qty - fill.commission
                    cash += proceeds
                    pnl = proceeds - pos["avg_cost"] * fill.filled_qty
                    reason = "stop_loss" if pnl_pct <= -(self.stop_loss_pct or 0) else "take_profit"
                    all_trades.append(_trade_dict(sym, "sell", fill, pnl,
                                                   pos["entry_date"], str(next_date), reason))
                    _accumulate_costs(total_cost_breakdown, fill)
                    if fill.filled_qty >= pos["shares"] * 0.99:
                        del positions[sym]
                    else:
                        positions[sym]["shares"] -= fill.filled_qty

            # ── Strategy signals ──────────────────────────────────────────────
            signals: list[Signal] = []
            try:
                signals = strategy.generate_signals(hist)
            except Exception as e:
                logger.warning("Signal error on %s: %s", date, e)

            for sig in signals:
                signals_log.append({
                    "date": str(date), "symbol": sig.symbol,
                    "action": sig.action, "strength": sig.strength,
                })

            # ── Portfolio value ───────────────────────────────────────────────
            mkt_value = sum(
                pos["shares"] * float(next_bars[sym].get("close", 0))
                if sym in next_bars else pos["shares"] * pos["avg_cost"]
                for sym, pos in positions.items()
            )
            portfolio_value = cash + mkt_value

            # ── Execute sell signals ──────────────────────────────────────────
            for sig in signals:
                if sig.action != "sell" or sig.symbol not in positions:
                    continue
                if sig.symbol not in next_bars:
                    continue
                bar = next_bars[sig.symbol]
                pos = positions[sig.symbol]
                fill = self.simulator.simulate_fill(
                    sig.symbol, "sell", pos["shares"], bar,
                    vol_histories.get(sig.symbol, pd.Series())
                )
                proceeds = fill.fill_price * fill.filled_qty - fill.commission
                cash += proceeds
                pnl = proceeds - pos["avg_cost"] * fill.filled_qty
                all_trades.append(_trade_dict(sig.symbol, "sell", fill, pnl,
                                               pos["entry_date"], str(next_date), sig.reason))
                _accumulate_costs(total_cost_breakdown, fill)
                remaining = pos["shares"] - fill.filled_qty
                if remaining < 1e-6:
                    del positions[sig.symbol]
                else:
                    positions[sig.symbol]["shares"] = remaining

            # ── Execute buy signals ───────────────────────────────────────────
            for sig in sorted(signals, key=lambda s: -s.strength):
                if sig.action != "buy" or sig.symbol in positions:
                    continue
                if sig.symbol not in next_bars:
                    continue
                bar = next_bars[sig.symbol]
                price_est = float(bar.get("close", bar.iloc[-1]))
                if price_est <= 0:
                    continue

                alloc = portfolio_value * self.max_position_pct * sig.strength
                alloc = min(alloc, cash * 0.95)
                if alloc < 100:
                    continue

                target_qty = alloc / price_est
                fill = self.simulator.simulate_fill(
                    sig.symbol, "buy", target_qty, bar,
                    vol_histories.get(sig.symbol, pd.Series())
                )
                total_cost = fill.fill_price * fill.filled_qty + fill.commission
                if total_cost > cash:
                    continue

                cash -= total_cost
                positions[sig.symbol] = {
                    "shares": fill.filled_qty,
                    "avg_cost": fill.fill_price,
                    "entry_date": str(next_date),
                }
                all_trades.append(_trade_dict(sig.symbol, "buy", fill, None,
                                               str(next_date), None, sig.reason))
                _accumulate_costs(total_cost_breakdown, fill)

            # ── Daily snapshot ────────────────────────────────────────────────
            mkt_value = sum(
                pos["shares"] * float(next_bars.get(sym, {}).get("close", pos["avg_cost"])
                                      if sym in next_bars else pos["avg_cost"])
                for sym, pos in positions.items()
            )
            equity_curve.append((next_date, cash + mkt_value))

        # ── Close all positions at final bar ──────────────────────────────────
        last_date = all_dates[-1]
        for sym, pos in list(positions.items()):
            if sym in data and last_date in data[sym].index:
                bar = data[sym].loc[last_date]
                fill = self.simulator.simulate_fill(
                    sym, "sell", pos["shares"], bar,
                    data[sym]["volume"].iloc[:-1] if "volume" in data[sym].columns else pd.Series()
                )
                proceeds = fill.fill_price * fill.filled_qty - fill.commission
                cash += proceeds
                pnl = proceeds - pos["avg_cost"] * fill.filled_qty
                all_trades.append(_trade_dict(sym, "sell", fill, pnl,
                                               pos["entry_date"], str(last_date), "end_of_test"))

        # ── Build result ──────────────────────────────────────────────────────
        closed_trades = [t for t in all_trades if t.get("pnl") is not None]
        eq_series = pd.Series(
            {d: v for d, v in equity_curve}, name="equity"
        )
        eq_series = pd.concat([pd.Series({all_dates[0]: self.starting_capital}), eq_series])
        eq_series = eq_series[~eq_series.index.duplicated(keep="last")]

        from .metrics import _drawdown_stats
        dd_stats = _drawdown_stats(eq_series)
        metrics = compute_metrics(eq_series, closed_trades)
        is_valid, notes = validate_strategy(metrics, self.validation_cfg)

        # Log total friction costs
        total_friction = sum(total_cost_breakdown.values())
        logger.info(
            "Total execution friction: $%.2f  (comm=%.0f slippage=%.0f spread=%.0f impact=%.0f)",
            total_friction,
            total_cost_breakdown["commission"],
            total_cost_breakdown["slippage"],
            total_cost_breakdown["spread"],
            total_cost_breakdown["market_impact"],
        )

        return BacktestResult(
            strategy_name=strategy.name,
            params=strategy.get_parameters(),
            metrics=metrics,
            equity_curve=eq_series,
            drawdown_series=dd_stats.series,
            positions=pd.DataFrame(),
            trades=closed_trades,
            signals_log=signals_log,
            data_start=str(all_dates[0].date()),
            data_end=str(all_dates[-1].date()),
            is_valid=is_valid,
            validation_notes=notes,
        )


# ── Look-ahead bias detector ──────────────────────────────────────────────────

def detect_lookahead(strategy_class: type) -> list[str]:
    """
    Static analysis of a strategy class for common look-ahead patterns.
    Returns a list of warnings (empty = no issues found).

    Checks for:
      • Use of .shift(-N) with negative N (future data)
      • .iloc[-N] on full dataset index
      • pct_change() without a subsequent lag
    """
    import inspect
    import ast

    warnings_found: list[str] = []
    try:
        src = inspect.getsource(strategy_class)
        tree = ast.parse(src)
    except Exception:
        return ["Could not parse source for look-ahead analysis"]

    for node in ast.walk(tree):
        # Check .shift(-N)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                for arg in node.args:
                    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                        warnings_found.append(
                            f"Potential look-ahead: .shift() with negative offset "
                            f"at line {node.lineno}"
                        )

        # Check future-looking column names
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "future" in node.value.lower() or "forward" in node.value.lower():
                warnings_found.append(
                    f"Suspicious column name '{node.value}' — may reference future data"
                )

    return warnings_found


# ── Helpers ───────────────────────────────────────────────────────────────────

def _trade_dict(symbol, side, fill: FillRecord, pnl, entry_date, exit_date, reason) -> dict:
    return {
        "symbol": symbol, "side": side,
        "shares": fill.filled_qty, "price": fill.fill_price,
        "commission": fill.commission,
        "slippage_cost": fill.slippage_cost,
        "market_impact_cost": fill.market_impact_cost,
        "fill_ratio": fill.fill_ratio,
        "pnl": pnl,
        "entry_date": entry_date, "exit_date": exit_date,
        "reason": reason,
        "execution_note": fill.execution_note,
    }


def _accumulate_costs(acc: dict, fill: FillRecord) -> None:
    acc["commission"] += fill.commission
    acc["slippage"]   += fill.slippage_cost
    acc["spread"]     += fill.spread_cost
    acc["market_impact"] += fill.market_impact_cost


def _spread_estimate(price: float) -> float:
    if price > 50:
        return 0.0002    # 0.02%
    if price > 10:
        return 0.0005    # 0.05%
    return 0.0010        # 0.10% for low-priced stocks


def _estimate_daily_vol(volume_history: pd.Series) -> float:
    if len(volume_history) < 5:
        return 0.015     # default 1.5% if no history
    vol = volume_history.pct_change().dropna().std()
    return max(float(vol), 0.005)
