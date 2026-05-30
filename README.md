# Stock System

A professional quantitative investment platform built for systematic strategy research, validation, and live deployment. The system enforces institutional-grade risk controls, statistical validation, and a formal research-to-live pipeline at every stage.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        quant_platform/                          │
│                                                                 │
│  strategies/ ──► research/ ──► governance/ ──► execution/       │
│  (signals)       (validate)     (lifecycle)     (orders)        │
│                      │               │               │          │
│                  factors/       risk/ limits    portfolio/       │
│                  (ranking)    (emergency)      (allocation)     │
│                      │               │               │          │
│                   ml/ ai/       reporting/       api/            │
│                 (alpha)        (attribution)   (FastAPI)        │
└─────────────────────────────────────────────────────────────────┘
         ▲                                            ▼
   live_trader/                                  dashboard/
  (daily runner)                               (Next.js UI)
         ▲
 backtesting_engine/
  (offline CSV)
```

---

## Modules

| Module | Purpose |
|--------|---------|
| `quant_platform/` | Institutional quant platform — research, risk, execution |
| `live_trader/` | Daily automated trading bot (paper & live) |
| `backtesting_engine/` | Lightweight offline backtester with CSV data |
| `dashboard/` | Next.js web UI for live monitoring |

---

## Quant Platform

The core of the system. Structured in layers so every component has a single responsibility.

### Module Map

```
quant_platform/
├── core/
│   └── database.py              SQLite persistence (all platform state)
│
├── strategies/
│   ├── base.py                  BaseStrategy ABC, Signal, ParameterSpace
│   ├── examples.py              MA Crossover, RSI Mean Reversion, Momentum
│   └── registry.py             Central strategy registry
│
├── research/                    ── Strategy Research ──
│   ├── metrics.py               CAGR, Sharpe, Sortino, Calmar, MaxDD, WinRate, PF, Expectancy
│   ├── backtester.py            Event-driven backtester (v1, simple slippage)
│   ├── backtester_v2.py         Institutional backtester (market impact, ADV, partial fills)
│   ├── walk_forward.py          Walk-forward optimisation (IS/OOS rolling windows)
│   ├── monte_carlo.py           Bootstrap Monte Carlo (10k paths, ruin probability)
│   ├── optimizer.py             Bayesian parameter search (Optuna)
│   ├── alpha_validator.py       Statistical significance, regime analysis, decay detection
│   └── strategy_lab.py          Full research pipeline orchestrator
│
├── governance/                  ── Strategy Lifecycle ──
│   ├── strategy_governor.py     State machine (Research→Paper→Live→Paused→Retired)
│   └── pipeline.py              Stage-gate promotion with pass/fail criteria
│
├── factors/
│   └── engine.py                Factor scoring: Momentum, Value, Quality, Low-Vol, Growth
│
├── portfolio/
│   └── constructor.py           Equal Weight, Risk Parity, Vol-Target, Kelly, MVO
│
├── risk/
│   ├── engine.py                VaR (95/99%), CVaR, stress tests, sector exposure
│   ├── loss_limits.py           Daily/weekly/monthly PnL limits with auto-actions
│   └── emergency.py             Global kill switch, strategy kill, emergency liquidation
│
├── ml/
│   ├── features.py              10 price/volume/momentum features
│   ├── pipeline.py              XGBoost + LightGBM + RF ensemble, walk-forward training
│   └── governance.py            Model versioning, PSI drift detection, retraining schedule
│
├── ai/
│   └── research_agent.py        Claude-powered strategy hypothesis generation and evaluation
│
├── execution/
│   ├── brokers/base.py          Abstract broker interface
│   ├── brokers/paper.py         Full paper broker (slippage, commission, fills)
│   ├── order_manager.py         OMS: submit, reconcile, deduplicate, fill history
│   └── position_sizer.py        Signal confidence × Kelly fraction sizing
│
├── reporting/
│   └── attribution.py           Strategy / asset / sector PnL attribution, monthly reports
│
├── api/
│   └── main.py                  FastAPI backend (15 endpoints for the dashboard)
│
└── config.yaml                  Single config for all modules
```

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r quant_platform/requirements.txt
```

### Start the API backend

```bash
uvicorn quant_platform.api.main:app --reload --port 8000
```

---

## Strategy Lifecycle

Every strategy must pass through formal stage gates before touching real capital.

```
Research
   │  promote_to_backtesting()
   ▼
Backtesting ── Strategy Lab: baseline + WFO + Monte Carlo + Alpha Validation
   │  evaluate_backtest()  ──  requires OOS Sharpe ≥ 0.5, MaxDD ≤ 20%, ≥ 50 trades
   ▼
Paper Trading ── Live paper broker, minimum 21 trading days
   │  evaluate_paper_run() ──  requires return > 0, Sharpe ≥ 0.4, no day < -3%
   ▼
Approved ── Awaiting PM sign-off
   │  go_live(allocation_pct=0.05)
   ▼
Live ── Active trading, daily monitoring
   │  Auto-pauses if: drawdown > 15% OR rolling Sharpe < 0.5 OR 10 consecutive losses
   ▼
Paused / Retired
```

### Strategy Governance API

```python
from quant_platform.governance.strategy_governor import StrategyGovernor
from quant_platform.governance.pipeline import ResearchPipeline

gov = StrategyGovernor(config)
pipeline = ResearchPipeline(config, governor=gov)

# Register and promote through stages
gov.register("strat-001", "RSI Mean Reversion", allocation_pct=0.10)
pipeline.start_backtesting("strat-001")
pipeline.evaluate_backtest("strat-001", wfo_result, baseline_result)

run_id = pipeline.start_paper_run("strat-001", starting_capital=100_000)
pipeline.evaluate_paper_run("strat-001", run_id, paper_equity, trades)
pipeline.deploy_live("strat-001", allocation_pct=0.05)
```

---

## Strategy Research

### Run the full research pipeline

```python
from quant_platform.research.strategy_lab import StrategyLab
from quant_platform.strategies.examples import RSIMeanReversionStrategy
import yaml

config = yaml.safe_load(open("quant_platform/config.yaml"))
lab = StrategyLab(config)

# Fetches data, optimises, runs WFO, runs Monte Carlo, persists all results
results = lab.run_full_pipeline(
    strategy_class=RSIMeanReversionStrategy,
    symbols=["AAPL", "MSFT", "GOOGL", "NVDA"],
    days=756,
)
# results["overall_verdict"] → "APPROVED" or "REJECTED"
```

### Alpha Validation

```python
from quant_platform.research.alpha_validator import AlphaValidator

validator = AlphaValidator()
report = validator.validate(equity_series, strategy_id="strat-001")
report.print_report()
# → t-test p-value, bootstrap Sharpe CI, Information Ratio,
#   regime performance (bull/bear/sideways), CUSUM decay alert,
#   recommendation: CONTINUE | WATCH | REDUCE | PAUSE | RETIRE
```

### Institutional Backtester (v2)

Adds realistic execution on top of the base backtester:

| Feature | Detail |
|---------|--------|
| Market impact | √(participation rate) × daily vol × impact factor |
| ADV constraint | Max 10% of average daily volume per order |
| Partial fills | Fill only what liquidity allows |
| Bid/ask spread | 0.02–0.10% based on price tier |
| Gap risk | 0.5% daily probability of ±5% overnight shock |
| Look-ahead detection | Static AST analysis of strategy source |
| Assumptions report | Printed before every backtest |

```python
from quant_platform.research.backtester_v2 import BacktesterV2, ExecutionConfig

bt = BacktesterV2(
    starting_capital=100_000,
    execution=ExecutionConfig(
        market_impact_factor=0.10,
        max_adv_participation=0.10,
        gap_risk_enabled=True,
    ),
)
result = bt.run(strategy, data)
```

---

## Risk Management

### Portfolio loss limits

Automatic actions trigger when PnL crosses thresholds:

| Window | Warn | Reduce (−50% alloc) | Halt |
|--------|------|---------------------|------|
| Daily | −1% | −2% | −3% |
| Weekly | −2% | −4% | −6% |
| Monthly | −4% | −8% | −12% |

```python
from quant_platform.risk.loss_limits import LossLimitManager

lm = LossLimitManager(config)
result = lm.check(portfolio_nav_series)

if not result.trading_allowed:
    # Halt — do not submit any orders
    pass
elif result.recommended_allocation_scale < 1.0:
    # Reduce all positions proportionally
    pass
```

### Emergency controls

```python
from quant_platform.risk.emergency import EmergencyController

ec = EmergencyController(config)

# Check before every order
if not ec.is_trading_allowed(strategy_id="strat-001"):
    return

# On breach — stop everything
ec.activate_global_kill("Monthly loss limit breached")

# Flatten all positions immediately
ec.emergency_liquidate(broker, positions, prices)

# Kill a single strategy, keep others running
ec.kill_strategy("strat-001", reason="Drawdown > 20%")
```

State survives process restarts — restored from the database on startup.

---

## Portfolio Construction

Five allocation methods, all configurable in `config.yaml`:

| Method | Description |
|--------|-------------|
| `equal_weight` | 1/N across all positions |
| `risk_parity` | Equal risk contribution (SLSQP optimised) |
| `volatility_target` | Scale to hit 10% portfolio vol |
| `kelly` | f* = Σ⁻¹μ, with 25% fractional Kelly |
| `mvo` | Maximise Sharpe via quadratic programming |

```python
from quant_platform.portfolio.constructor import PortfolioConstructor

pc = PortfolioConstructor(config)
allocation = pc.allocate(symbols, returns_df)
# allocation.weights → {"AAPL": 0.18, "MSFT": 0.22, ...}

rebalance_trades = pc.rebalance_trades(allocation, current_weights)
```

---

## Factor Engine

Ranks the investment universe daily across five cross-sectional factors:

| Factor | Signal |
|--------|--------|
| Momentum | 12-month minus 1-month return (Jegadeesh-Titman) |
| Value | Earnings yield (1 / trailing P/E) |
| Quality | Return on Equity (ROE) |
| Low Volatility | Inverse 252-day realised volatility |
| Growth | Year-over-year revenue growth |

All factors are cross-sectionally z-scored and blended into a composite rank. The top N symbols by composite score form the investment universe.

---

## Machine Learning Alpha

An ensemble of XGBoost, LightGBM, and Random Forest trained on 10 price/volume features with walk-forward retraining.

**Features:** 5-day, 20-day, 60-day momentum · 20-day and 60-day volatility · RSI(14) · MACD signal · Bollinger band position · Volume ratio · Distance from 52-week high

**Output per symbol:** `prob_up`, `confidence`, `expected_return`, `model_agreement`

**Governance:** PSI drift detection triggers automatic retraining when feature distributions shift. Every model version is stored with its validation AUC, feature importance, and drift score.

---

## AI Strategy Discovery

Uses Claude to generate, test, and rank novel strategy hypotheses automatically.

```python
from quant_platform.ai.research_agent import AIResearchAgent

agent = AIResearchAgent(config, strategy_registry=REGISTRY, lab=lab)
results = agent.discover(symbols, market_context="High inflation environment", days=756)
# Returns ranked list of approved/rejected hypotheses with OOS Sharpe scores
```

---

## Performance Attribution

Monthly reports decompose PnL by strategy, asset, and sector.

```python
from quant_platform.reporting.attribution import AttributionEngine

ae = AttributionEngine()
report = ae.generate_current_month()
report.print_report()
# → Strategy attribution, sector breakdown, top 5 contributors/detractors
```

---

## Live Trader

A standalone daily trading bot that runs independently of the quant platform.

```
live_trader/
├── config.yaml          Universe, strategy, and risk settings
├── main.py              CLI entry point
├── runner.py            Daily cycle: fetch → signal → risk → execute → report
├── strategies/          MA Crossover, RSI, Momentum
├── risk.py              Stop-loss, take-profit, drawdown halt
├── portfolio.py         JSON-backed portfolio state
├── execution/
│   ├── paper_broker.py  Simulated fills
│   └── alpaca_broker.py Alpaca live trading stub
├── data.py              yfinance + ccxt data fetcher
├── reporter.py          Console + JSON daily report
├── state/               Auto-created portfolio state
└── reports/             Auto-created daily reports
```

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r live_trader/requirements.txt
```

### Commands

```bash
python -m live_trader.main              # Run one cycle now
python -m live_trader.main --dry-run    # Signals only, no execution
python -m live_trader.main --schedule   # Run daily at 21:00 UTC
python -m live_trader.main --status     # Print portfolio status
python -m live_trader.main --reset      # Reset to starting capital
```

### Configuration (`live_trader/config.yaml`)

```yaml
trading:
  mode: paper            # paper | live

universe:
  stocks: [AAPL, MSFT, GOOGL, AMZN, NVDA, SPY, QQQ]
  crypto: [BTC/USDT, ETH/USDT, SOL/USDT]

strategy:
  active: rsi_mean_reversion

risk:
  starting_capital: 10000.0
  max_position_pct: 0.20
  max_drawdown_pct: 0.15
  stop_loss_pct: 0.05
  take_profit_pct: 0.15
```

---

## Backtesting Engine

A lightweight offline backtester for rapid CSV-based strategy exploration.

```
backtesting_engine/
├── data/sample_data.csv          AAPL-like OHLCV data (2020)
├── strategies/
│   └── moving_average_crossover.py
├── engine.py                     Core backtest loop
├── portfolio.py                  Cash and position tracking
├── metrics.py                    Performance statistics
└── main.py                       CLI entry point
```

### Run

```bash
cd backtesting_engine
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python main.py                              # Default parameters
python main.py --csv data/your_data.csv     # Your own OHLCV data
python main.py --short 5 --long 20 --capital 50000
```

### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--csv` | sample_data.csv | OHLCV CSV path |
| `--short` | 10 | Short MA window (days) |
| `--long` | 30 | Long MA window (days) |
| `--capital` | 10000 | Starting capital ($) |
| `--size` | 1.0 | Position size fraction |
| `--comm` | 0.001 | Commission rate |
| `--slip` | 0.001 | Slippage rate |
| `--no-plot` | — | Skip chart output |

---

## Dashboard

A Next.js web UI that reads live portfolio state and daily reports from the live trader.

```
dashboard/
├── src/app/
│   ├── page.tsx                 Dashboard UI (dark theme, auto-refresh)
│   ├── layout.tsx
│   ├── globals.css
│   └── api/
│       ├── portfolio/route.ts   Reads live_trader/state/portfolio.json
│       └── reports/route.ts     Reads live_trader/reports/*.json
├── package.json
├── tailwind.config.ts
└── next.config.ts
```

### Run

```bash
cd dashboard
npm install
npm run dev          # http://localhost:3000
```

### Panels

| Panel | Content |
|-------|---------|
| KPI row | Equity, cash %, total return, drawdown, open positions, trades |
| Equity chart | Area chart of NAV over time |
| Open positions | Symbol, shares, avg cost, current price, P&L % |
| Recent trades | Last 10 trades with action badge and reason |
| Today's decisions | Risk manager actions from the latest run |
| Strategy signals | Strength bars per symbol |

Auto-refreshes every 30 seconds.

---

## Design Principles

| Principle | Implementation |
|-----------|---------------|
| No look-ahead bias | Backtester slices `data[:t]` before each signal call; static AST detector on strategy code |
| Anti-overfitting | Walk-forward requires OOS Sharpe ≥ 50% of IS Sharpe |
| Risk-adjusted returns | Sharpe / Sortino / Calmar are primary metrics — win rate is not |
| Fractional Kelly | 25% of full Kelly to prevent Kelly ruin |
| Risk-first halting | Hard halt on drawdown, loss limit breach, and sector concentration |
| Statistical rigor | t-test + bootstrap CI before any strategy is promoted |
| Broker-agnostic | All brokers implement `BaseBroker` — swap with one config line |
| Audit trail | Every state change, kill switch, and limit breach is logged to SQLite |

---

## Requirements

- Python 3.11+
- Node.js 18+
