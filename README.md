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
| `dashboard/` | Next.js web UI for live monitoring and research |

---

## Quant Platform

The core of the system. Structured in layers so every component has a single responsibility.

### Module Map

```
quant_platform/
├── core/
│   ├── database.py              SQLite persistence (all platform state)
│   └── cache.py                 In-memory price/data cache
│
├── strategies/
│   ├── base.py                  BaseStrategy ABC, Signal, ParameterSpace
│   ├── examples.py              MA Crossover, RSI Mean Reversion, Momentum
│   └── registry.py             Central strategy registry
│
├── research/                    ── Strategy Research ──
│   ├── metrics.py               CAGR, Sharpe, Sortino, Calmar, MaxDD, WinRate, PF, Expectancy
│   ├── backtester.py            Event-driven backtester (slippage + commission)
│   ├── walk_forward.py          Walk-forward optimisation (IS/OOS rolling windows)
│   ├── monte_carlo.py           Bootstrap Monte Carlo (10k paths, ruin probability)
│   ├── optimizer.py             Bayesian parameter search (Optuna)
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
│   └── engine.py                VaR (95/99%), CVaR, stress tests, sector exposure
│
├── ml/
│   ├── features.py              10 price/volume/momentum features
│   └── pipeline.py              XGBoost + LightGBM + RF ensemble, walk-forward training
│
├── ai/
│   └── research_agent.py        Claude-powered strategy hypothesis generation and evaluation
│
├── execution/
│   └── brokers/
│       ├── base.py              Abstract broker interface
│       └── paper.py             Full paper broker (slippage, commission, fills)
│
├── api/
│   └── main.py                  FastAPI backend (17 endpoints for the dashboard)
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

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/status` | Platform health + last run info |
| GET | `/api/portfolio` | Current NAV, positions, equity history |
| GET | `/api/portfolio/history` | Daily NAV history for charting |
| GET | `/api/risk` | Latest risk report |
| GET | `/api/risk/history` | Risk metrics over time |
| GET | `/api/research` | All backtest runs summary |
| GET | `/api/research/{id}` | Single backtest detail |
| POST | `/api/research/run` | Trigger a new backtest |
| GET | `/api/research/wfo` | Walk-forward results list |
| GET | `/api/factors` | Latest factor scores and rankings |
| GET | `/api/factors/history` | Factor score history |
| GET | `/api/signals` | Recent signals |
| GET | `/api/trades` | Trade journal |
| POST | `/api/ml/train` | Trigger ML model training |
| GET | `/api/ml/predictions` | Latest ML predictions |
| POST | `/api/ai/discover` | Trigger AI strategy discovery session |

---

## Strategy Lifecycle

Every strategy must pass through formal stage gates before touching real capital.

```
Research
   │  promote_to_backtesting()
   ▼
Backtesting ── Strategy Lab: baseline + WFO + Monte Carlo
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

---

## Risk Management

The risk engine computes portfolio-level metrics on each cycle:

| Metric | Detail |
|--------|--------|
| VaR (95% / 99%) | Historical value-at-risk |
| CVaR | Conditional value-at-risk (expected shortfall) |
| Stress tests | Scenario shocks applied to current positions |
| Sector exposure | Concentration limits by sector |

```python
from quant_platform.risk.engine import RiskEngine

re = RiskEngine(config)
report = re.compute(positions, returns_df)
```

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

## Live Trader

A standalone daily trading bot that runs independently of the quant platform.

```
live_trader/
├── config.yaml          Universe, strategy, and risk settings
├── main.py              CLI entry point
├── runner.py            Daily cycle: fetch → signal → risk → execute → report
├── cache.py             Intraday price cache
├── strategies/
│   ├── base.py
│   ├── ma_crossover.py
│   ├── momentum.py
│   └── rsi_mean_reversion.py
├── risk/
│   └── manager.py       Stop-loss, take-profit, drawdown halt
├── portfolio.py         JSON-backed portfolio state
├── data/
│   └── fetcher.py       yfinance + ccxt data fetcher
├── execution/
│   ├── paper_broker.py  Simulated fills
│   └── alpaca_broker.py Alpaca live trading stub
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

A Next.js web UI with three pages — live portfolio monitoring, a stocks watchlist, and a quant research/backtesting lab.

```
dashboard/
├── src/app/
│   ├── page.tsx                 Portfolio dashboard (dark theme, auto-refresh)
│   ├── stocks/page.tsx          Stocks watchlist with real-time prices and indicators
│   ├── backtest/page.tsx        Quant research backtesting lab
│   ├── layout.tsx
│   ├── globals.css
│   └── api/
│       ├── portfolio/route.ts   Reads live_trader/state/portfolio.json
│       ├── reports/route.ts     Reads live_trader/reports/*.json
│       └── prices/route.ts      Live price feed (proxies yfinance via backend)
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

### Pages

#### Portfolio Dashboard (`/`)

| Panel | Content |
|-------|---------|
| KPI row | Equity, cash %, total return, drawdown, open positions, trades |
| Equity chart | Area chart of NAV over time |
| Open positions | Symbol, shares, avg cost, current price, P&L % |
| Recent trades | Last 10 trades with action badge and reason |
| Today's decisions | Risk manager actions from the latest run |
| Strategy signals | Strength bars per symbol |

Auto-refreshes every 30 seconds.

#### Stocks Watchlist (`/stocks`)

Real-time price ticker with pinnable symbols. For each stock:
- Live price, change, and change % with colour coding
- Sparkline (intraday price mini-chart)
- Detailed price chart with selectable overlays: SMA 20, SMA 50, EMA 9, VWAP

#### Quant Research (`/backtest`)

Full browser-based backtesting lab. Supports 10 built-in strategies and 7 analysis modes:

**Strategies:** MA Crossover · RSI Mean Reversion · Bollinger Bands · Momentum · Turtle Trading · Donchian Channel · Supertrend · Connors RSI · VWAP Reversion · ATR Breakout

**Modes:**

| Mode | Description |
|------|-------------|
| Single | Backtest one strategy on one symbol; shows equity curve, price series with indicators, and full trade list |
| Compare | Rank all strategies on a symbol by Sharpe, Sortino, Calmar, CAGR, Profit Factor, or custom |
| Walk-Forward | Rolling IS/OOS windows with per-fold metrics and aggregate statistics |
| Portfolio | Multi-asset portfolio backtest (Dual Momentum or Risk Parity) |
| Auto | Automated parameter sweep across the strategy grid |
| Rotation | Sector rotation with configurable lookback |
| Monte Carlo | Bootstrap simulation with confidence bands |

---

## Design Principles

| Principle | Implementation |
|-----------|---------------|
| No look-ahead bias | Backtester slices `data[:t]` before each signal call |
| Anti-overfitting | Walk-forward requires OOS Sharpe ≥ 50% of IS Sharpe |
| Risk-adjusted returns | Sharpe / Sortino / Calmar are primary metrics — win rate is not |
| Fractional Kelly | 25% of full Kelly to prevent Kelly ruin |
| Risk-first halting | Hard halt on drawdown and loss limit breach |
| Statistical rigor | t-test + bootstrap CI before any strategy is promoted |
| Broker-agnostic | All brokers implement `BaseBroker` — swap with one config line |
| Audit trail | Every state change and limit breach is logged to SQLite |

---

## Requirements

- Python 3.11+
- Node.js 18+
