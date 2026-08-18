"""Template-based strategy candidate generator.

Each template defines a strategy pattern (entry rules, exit rules, risk params)
with a parameter grid.  generate_candidates() expands every combination.
"""
from __future__ import annotations

import itertools
from typing import Callable

from .definitions import (
    FactorType,
    RiskRules,
    StrategyDefinition,
    StrategyRules,
    UNIVERSES,
)


# Every template has these keys:
#   template   : unique string id used for filtering
#   name_fmt   : format string accepting param dict
#   factors    : list[FactorType] for display
#   params     : dict[name → list[values]] for grid expansion
#   entry      : Callable[params] → list[str]  (rule strings)
#   exit       : Callable[params] → list[str]
#   risk       : Callable[params] → RiskRules
#   skip_if    : Callable[params] → bool | None

_TEMPLATES: list[dict] = [
    # ── RSI Mean Reversion ─────────────────────────────────────────────────────
    {
        "template": "RSI_MEAN_REVERSION",
        "name_fmt": "RSI-{rsi_period} Mean Reversion (<{entry_rsi}→>{exit_rsi})",
        "factors":  [FactorType.RSI, FactorType.MEAN_REVERSION],
        "params":   {"rsi_period": [7, 10, 14], "entry_rsi": [25, 30], "exit_rsi": [55, 65]},
        "entry":    lambda p: [f"RSI_{p['rsi_period']} < {p['entry_rsi']}"],
        "exit":     lambda p: [f"RSI_{p['rsi_period']} > {p['exit_rsi']}"],
        "risk":     lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=3.0, maxHoldDays=15),
        "skip_if":  None,
    },
    {
        "template": "RSI_WITH_MA_FILTER",
        "name_fmt": "RSI-{rsi_period} MR + SMA-{ma_period} Filter",
        "factors":  [FactorType.RSI, FactorType.MEAN_REVERSION, FactorType.MOVING_AVERAGE],
        "params":   {
            "rsi_period": [7, 14],
            "entry_rsi":  [25, 30],
            "exit_rsi":   [55, 65],
            "ma_period":  [50, 100, 200],
        },
        "entry": lambda p: [
            f"RSI_{p['rsi_period']} < {p['entry_rsi']}",
            f"Close > SMA_{p['ma_period']}",
        ],
        "exit":    lambda p: [f"RSI_{p['rsi_period']} > {p['exit_rsi']}"],
        "risk":    lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=4.0, maxHoldDays=15),
        "skip_if": None,
    },
    # ── Moving Average Crossover ────────────────────────────────────────────────
    {
        "template": "MA_CROSSOVER",
        "name_fmt": "SMA-{fast} / SMA-{slow} Crossover",
        "factors":  [FactorType.MOVING_AVERAGE, FactorType.TREND_FOLLOWING],
        "params":   {"fast": [10, 20, 50], "slow": [50, 100, 200]},
        "entry":    lambda p: [f"SMA_{p['fast']} crossabove SMA_{p['slow']}"],
        "exit":     lambda p: [f"SMA_{p['fast']} crossbelow SMA_{p['slow']}"],
        "risk":     lambda p: RiskRules(stopLossATR=2.5, takeProfitATR=5.0, maxHoldDays=60),
        "skip_if":  lambda p: p["fast"] >= p["slow"],
    },
    # ── Trend Following ─────────────────────────────────────────────────────────
    {
        "template": "TREND_FOLLOWING",
        "name_fmt": "Trend: SMA-{ma_period} + MOM-{mom_period}",
        "factors":  [FactorType.TREND_FOLLOWING, FactorType.MOVING_AVERAGE, FactorType.MOMENTUM],
        "params":   {"ma_period": [50, 100, 200], "mom_period": [10, 20, 60]},
        "entry": lambda p: [
            f"Close > SMA_{p['ma_period']}",
            f"MOM_{p['mom_period']} > 0",
        ],
        "exit":    lambda p: [f"Close < SMA_{p['ma_period']}"],
        "risk":    lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=6.0, maxHoldDays=60),
        "skip_if": None,
    },
    {
        "template": "DUAL_MA_TREND",
        "name_fmt": "Dual MA Trend: SMA-{fast} > SMA-{slow}",
        "factors":  [FactorType.TREND_FOLLOWING, FactorType.MOVING_AVERAGE],
        "params":   {"fast": [20, 50], "slow": [100, 200]},
        "entry": lambda p: [
            f"Close > SMA_{p['fast']}",
            f"SMA_{p['fast']} > SMA_{p['slow']}",
        ],
        "exit":    lambda p: [f"Close < SMA_{p['fast']}"],
        "risk":    lambda p: RiskRules(stopLossATR=2.5, takeProfitATR=5.0, maxHoldDays=90),
        "skip_if": None,
    },
    # ── Momentum ────────────────────────────────────────────────────────────────
    {
        "template": "MOMENTUM_CONTINUATION",
        "name_fmt": "Momentum-{mom_period} + SMA-{ma_period}",
        "factors":  [FactorType.MOMENTUM, FactorType.TREND_FOLLOWING],
        "params":   {"mom_period": [20, 60, 120], "ma_period": [20, 50, 100]},
        "entry": lambda p: [
            f"MOM_{p['mom_period']} > 0",
            f"Close > SMA_{p['ma_period']}",
        ],
        "exit":    lambda p: [f"MOM_{p['mom_period']} < 0"],
        "risk":    lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=5.0, maxHoldDays=45),
        "skip_if": None,
    },
    # ── Breakout ────────────────────────────────────────────────────────────────
    {
        "template": "BREAKOUT",
        "name_fmt": "Price Breakout {lookback}d High",
        "factors":  [FactorType.BREAKOUT],
        "params":   {"lookback": [20, 55, 100, 252]},
        "entry":    lambda p: [f"Close > High_{p['lookback']}"],
        "exit":     lambda p: [f"Close < Low_{p['lookback']}"],
        "risk":     lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=4.0, maxHoldDays=60),
        "skip_if":  None,
    },
    {
        "template": "VOLUME_BREAKOUT",
        "name_fmt": "Volume Surge Breakout {lookback}d",
        "factors":  [FactorType.VOLUME, FactorType.BREAKOUT],
        "params":   {"lookback": [20, 55]},
        "entry": lambda p: [
            "Volume > Volume_SMA_20",
            f"Close > High_{p['lookback']}",
        ],
        "exit":    lambda p: ["Close < SMA_20"],
        "risk":    lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=3.0, maxHoldDays=20),
        "skip_if": None,
    },
    # ── Mean Reversion ──────────────────────────────────────────────────────────
    {
        "template": "MEAN_REVERSION_MA",
        "name_fmt": "Mean Reversion: {threshold}% below SMA-{ma_period}",
        "factors":  [FactorType.MEAN_REVERSION, FactorType.MOVING_AVERAGE],
        "params":   {"ma_period": [20, 50], "threshold": [5, 10]},
        "entry":    lambda p: [f"PCTDIST_{p['ma_period']} < {-p['threshold']/100:.2f}"],
        "exit":     lambda p: [f"PCTDIST_{p['ma_period']} > 0"],
        "risk":     lambda p: RiskRules(stopLossATR=2.5, takeProfitATR=3.0, maxHoldDays=15),
        "skip_if":  None,
    },
    # ── ATR / Volatility ────────────────────────────────────────────────────────
    {
        "template": "ATR_EXPANSION",
        "name_fmt": "ATR-{atr_period} Expansion Breakout",
        "factors":  [FactorType.ATR, FactorType.VOLATILITY, FactorType.BREAKOUT],
        "params":   {"atr_period": [14, 20]},
        "entry": lambda p: [
            "Close > SMA_20",
            f"ATR_{p['atr_period']} > ATR_SMA_50",
        ],
        "exit":    lambda p: [f"ATR_{p['atr_period']} < ATR_SMA_50"],
        "risk":    lambda p: RiskRules(stopLossATR=2.0, takeProfitATR=4.0, maxHoldDays=30),
        "skip_if": None,
    },
    # ── RSI + Momentum Recovery ─────────────────────────────────────────────────
    {
        "template": "OVERSOLD_RECOVERY",
        "name_fmt": "Oversold Recovery RSI-{rsi_period} + MOM-{mom_period}",
        "factors":  [FactorType.RSI, FactorType.MEAN_REVERSION, FactorType.MOMENTUM],
        "params":   {
            "rsi_period": [7, 14],
            "entry_rsi":  [30, 35],
            "mom_period": [3, 5],
        },
        "entry": lambda p: [
            f"RSI_{p['rsi_period']} < {p['entry_rsi']}",
            f"MOM_{p['mom_period']} > 0",
        ],
        "exit":    lambda p: [f"RSI_{p['rsi_period']} > 60"],
        "risk":    lambda p: RiskRules(stopLossATR=1.5, takeProfitATR=3.0, maxHoldDays=10),
        "skip_if": None,
    },
]


def _expand_template(
    tmpl: dict,
    universes: list[str],
) -> list[StrategyDefinition]:
    """Expand one template's param grid across all universes."""
    keys   = list(tmpl["params"].keys())
    values = list(tmpl["params"].values())
    out: list[StrategyDefinition] = []
    for combo in itertools.product(*values):
        p = dict(zip(keys, combo))
        if tmpl.get("skip_if") and tmpl["skip_if"](p):
            continue
        entry = tmpl["entry"](p)
        if not entry:
            continue
        for universe in universes:
            out.append(
                StrategyDefinition(
                    name=tmpl["name_fmt"].format(**p),
                    universe=universe,
                    factors=list(tmpl["factors"]),
                    rules=StrategyRules(
                        entry=entry,
                        exit=tmpl["exit"](p),
                        risk=tmpl["risk"](p),
                    ),
                    template=tmpl["template"],
                    params={**p, "universe": universe},
                )
            )
    return out


def _fair_quotas(n: int, sizes: dict[str, int]) -> dict[str, int]:
    """Distribute n slots evenly; saturated templates yield their surplus to others."""
    quotas: dict[str, int] = {nm: 0 for nm in sizes}
    active    = list(sizes)
    remaining = n

    while remaining > 0 and active:
        share = remaining // len(active)

        if share == 0:
            # Fewer slots than active templates — give 1 to largest-capacity first
            by_cap = sorted(active, key=lambda nm: sizes[nm], reverse=True)
            for nm in by_cap:
                if remaining <= 0:
                    break
                if sizes[nm] > quotas[nm]:
                    quotas[nm] += 1
                    remaining -= 1
            break

        for nm in active:
            cap = sizes[nm] - quotas[nm]
            quotas[nm] += min(share, cap)

        active    = [nm for nm in active if quotas[nm] < sizes[nm]]
        remaining = n - sum(quotas.values())

    return quotas


def generate_candidates(
    n: int | None = None,
    universes: list[str] | None = None,
    templates: list[str] | None = None,
) -> list[StrategyDefinition]:
    """
    Expand all templates × param grids × universes into StrategyDefinition objects.

    n          : cap on total returned (None = all)
    universes  : subset of UNIVERSES keys; None = all four
    templates  : subset of template names; None = all

    When n is set and multiple templates are selected, slots are distributed
    fairly so every template gets a proportional share.  If a template has
    fewer combinations than its quota, its surplus is redistributed to the rest.
    """
    target_universes   = universes or list(UNIVERSES.keys())
    selected_templates = [t for t in _TEMPLATES if not templates or t["template"] in templates]

    if not selected_templates:
        return []

    # Expand every selected template into its full combo list
    per_template: list[tuple[str, list[StrategyDefinition]]] = [
        (tmpl["template"], _expand_template(tmpl, target_universes))
        for tmpl in selected_templates
    ]

    # No cap: return everything
    if n is None:
        result: list[StrategyDefinition] = []
        for _, combos in per_template:
            result.extend(combos)
        return result

    # Cap with fair per-template quota
    sizes  = {name: len(combos) for name, combos in per_template}
    quotas = _fair_quotas(n, sizes)

    result = []
    for name, combos in per_template:
        result.extend(combos[: quotas[name]])

    return result[:n]  # safety guard
