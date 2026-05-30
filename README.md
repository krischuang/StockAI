# Stock System

A full-stack quantitative trading system with a backtesting engine, a live paper/live trading bot, and a Next.js dashboard for monitoring investment progress in real time.

---

## Modules

| Module | Description |
|--------|-------------|
| `backtesting_engine/` | Offline strategy backtester with CSV data |
| `live_trader/` | Daily automated trading bot (paper & live) |
| `dashboard/` | Next.js web UI to monitor portfolio live |

---

## Backtesting Engine

A clean backtesting framework for quantitative strategies.  
Built with pandas, numpy, and matplotlib — no heavyweight frameworks.

### Structure

```
backtesting_engine/
├── data/
│   └── sample_data.csv          # Sample AAPL-like OHLCV data (2020)
├── strategies/
│   └── moving_average_crossover.py
├── engine.py                    # Core backtest loop
├── portfolio.py                 # Cash, position, and trade tracking
├── metrics.py                   # Performance statistics
├── main.py                      # CLI entry point
└── requirements.txt
results/                         # Auto-created on first run
├── trades.csv
├── equity_curve.csv
└── equity_curve.png
```

### Setup

```bash
cd backtesting_engine
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
python main.py                                # sample data, default params
python main.py --csv data/your_data.csv       # your own OHLCV CSV
python main.py --short 5 --long 20 --capital 50000
python main.py --help                         # full option list
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--csv` | sample_data.csv | Path to OHLCV CSV |
| `--short` | 10 | Short MA window (days) |
| `--long` | 30 | Long MA window (days) |
| `--capital` | 10000 | Starting capital ($) |
| `--size` | 1.0 | Position size fraction |
| `--comm` | 0.001 | Commission rate |
| `--slip` | 0.001 | Slippage rate |
| `--no-plot` | — | Skip matplotlib chart |

### Output

```
=============================================
         BACKTEST PERFORMANCE SUMMARY
=============================================
  Starting Capital :    $10,000.00
  Ending Capital   :    $11,243.87
  Total Return     :        12.44%
  Annualized Return:        18.21%
  Sharpe Ratio     :        1.3421
  Max Drawdown     :        -8.52%
---------------------------------------------
  Total Trades     :             4
  Win Rate         :        75.00%
  Avg Win  ($)     :      $512.34
  Avg Loss ($)     :      -$187.22
=============================================
```

---

## Live Trader

An automated daily trading bot that fetches market data, generates signals, manages risk, and executes trades. Supports paper trading out of the box with an Alpaca stub for live trading.

### Structure

```
live_trader/
├── config.yaml              # Universe, strategy, and risk settings
├── main.py                  # CLI entry point
├── runner.py                # Full daily cycle orchestrator
├── strategies/              # MA crossover, RSI mean-reversion, momentum
├── risk.py                  # Position sizing, stop-loss, drawdown halt
├── portfolio.py             # Persistent JSON-backed portfolio state
├── execution/
│   ├── paper_broker.py      # Simulated execution
│   └── alpaca_broker.py     # Alpaca live trading stub
├── data.py                  # yfinance + ccxt market data fetcher
├── reporter.py              # Daily console + JSON report generator
├── state/portfolio.json     # Auto-created: live portfolio state
└── reports/                 # Auto-created: daily JSON reports
```

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r live_trader/requirements.txt
```

### Configure

Edit `live_trader/config.yaml` to set your universe, strategy, and risk limits:

```yaml
trading:
  mode: paper            # paper | live

universe:
  stocks: [AAPL, MSFT, GOOGL, AMZN, NVDA, SPY, QQQ]
  crypto: [BTC/USDT, ETH/USDT, SOL/USDT]

strategy:
  active: rsi_mean_reversion   # ma_crossover | rsi_mean_reversion | momentum

risk:
  starting_capital: 10000.0
  max_position_pct: 0.20
  max_drawdown_pct: 0.15
  stop_loss_pct: 0.05
  take_profit_pct: 0.15
```

### Run

```bash
# Single trading cycle now
python -m live_trader.main

# Dry run — signals only, no order execution
python -m live_trader.main --dry-run

# Scheduled — runs daily at the time set in config.yaml (21:00 UTC default)
python -m live_trader.main --schedule

# Print current portfolio status
python -m live_trader.main --status

# Reset paper portfolio to starting capital
python -m live_trader.main --reset
```

### Strategies

| Name | Description |
|------|-------------|
| `ma_crossover` | Buy when short MA crosses above long MA |
| `rsi_mean_reversion` | Buy oversold (RSI < 30), sell overbought (RSI > 70) |
| `momentum` | Buy top-N symbols by recent price momentum |

### Risk Controls

- Max position size per symbol (default 20% of portfolio)
- Max open positions at once (default 5)
- Stop-loss at -5% per position
- Take-profit at +15% per position
- Trading halts automatically if portfolio drawdown exceeds 15%

---

## Dashboard

A Next.js web UI that reads the live trader's portfolio state and daily reports, showing your investment progress in real time.

### Structure

```
dashboard/
├── src/app/
│   ├── page.tsx              # Main dashboard UI
│   ├── layout.tsx
│   ├── globals.css
│   └── api/
│       ├── portfolio/route.ts   # Reads live_trader/state/portfolio.json
│       └── reports/route.ts     # Reads live_trader/reports/*.json
├── package.json
├── tailwind.config.ts
└── next.config.ts
```

### Setup & Run

```bash
cd dashboard
npm install
npm run dev
```

Open `http://localhost:3000`.

### Features

| Panel | Content |
|-------|---------|
| KPI row | Total equity, cash %, total return, drawdown, open positions, trade count |
| Equity chart | Area chart of portfolio equity over time |
| Open positions | Symbol, shares, avg cost, current price, P&L % and dollar |
| Recent trades | Last 10 trades with buy/sell badge, price, and reason |
| Today's decisions | What the risk manager decided to act on this run |
| Strategy signals | Signal strength bars per symbol from the active strategy |

Auto-refreshes every 30 seconds. Shows live/stale/no-data status based on last run date.

---

## Requirements

- Python 3.11+
- Node.js 18+