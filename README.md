# Python Backtesting Engine

A simple, clean backtesting engine for quantitative trading strategies.  
Built with pandas, numpy, and matplotlib — no heavyweight frameworks.

---

## Project Structure

```
backtesting_engine/
├── data/
│   └── sample_data.csv          # Sample AAPL-like OHLCV data (2020)
├── strategies/
│   └── moving_average_crossover.py   # Signal generation logic
├── engine.py                    # Core backtest loop
├── portfolio.py                 # Cash, position, and trade tracking
├── metrics.py                   # Performance statistics
├── main.py                      # Entry point (CLI)
├── requirements.txt
results/                         # Auto-created on first run
├── trades.csv
├── equity_curve.csv
└── equity_curve.png
```

---

## Setup

### 1. Create a virtual environment (recommended)

```bash
cd backtesting_engine
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Backtest

### Quick start with sample data

```bash
cd backtesting_engine
python main.py
```

### Using your own CSV file

Your CSV must have these columns: `Date, Open, High, Low, Close, Volume`

```bash
python main.py --csv data/your_data.csv
```

### Full list of options

```
python main.py --help

  --csv       Path to OHLCV CSV file          (default: data/sample_data.csv)
  --short     Short moving average window      (default: 10 days)
  --long      Long moving average window       (default: 30 days)
  --capital   Starting capital in dollars      (default: $10,000)
  --size      Position size as fraction 0-1    (default: 1.0 = fully invested)
  --comm      Commission rate per trade        (default: 0.001 = 0.1%)
  --slip      Slippage rate per trade          (default: 0.001 = 0.1%)
  --no-plot   Skip the matplotlib chart
```

### Example with custom parameters

```bash
python main.py \
  --csv data/sample_data.csv \
  --short 5 \
  --long 20 \
  --capital 50000 \
  --comm 0.0005 \
  --slip 0.0005
```

---

## Output

After running, you'll find in the `results/` folder:

| File | Contents |
|------|----------|
| `trades.csv` | Entry/exit dates, prices, shares, P&L, return % per trade |
| `equity_curve.csv` | Daily portfolio value |
| `equity_curve.png` | Two-panel chart: price + signals / equity curve |

**Console output** shows a performance summary:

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

## How It Works

1. **Data loading** (`engine.py`) — reads your CSV, validates columns, sorts by date.
2. **Signal generation** (`strategies/moving_average_crossover.py`) — computes short and long SMAs, marks the crossover days as buy (+1) or sell (-1) signals.
3. **Backtest loop** (`engine.py → run_backtest`) — walks through each trading day, calls `portfolio.buy()` or `portfolio.sell()` when a signal fires.
4. **Portfolio** (`portfolio.py`) — tracks cash, open position, applies commission and slippage, records every trade.
5. **Metrics** (`metrics.py`) — computes total return, annualized return, Sharpe ratio, max drawdown, win rate.
6. **Output** (`main.py`) — saves CSVs to `results/`, plots the equity curve.

---

## Extending the Engine

| Task | Where to look |
|------|---------------|
| Add a new strategy | Create `strategies/my_strategy.py` with a `generate_signals(df)` function; import it in `main.py` |
| Add a new metric | Add a function to `metrics.py` |
| Add short-selling | Add a `short()` method to `Portfolio` |
| Fetch live data | `import yfinance as yf; df = yf.download("AAPL", start="2020-01-01")` then pass to `run_backtest` |

---

## Requirements

- Python 3.11+
- pandas
- numpy
- matplotlib
- yfinance *(optional — only needed for live data downloads)*
