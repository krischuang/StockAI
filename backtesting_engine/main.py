"""
main.py
Entry point for the backtesting engine.

Usage:
    python main.py                        # uses sample data with default settings
    python main.py --csv data/my_data.csv --short 10 --long 30 --capital 10000
"""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from engine import load_data, run_backtest
from strategies.moving_average_crossover import generate_signals
from metrics import compute_metrics, print_metrics


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Simple Moving Average Crossover Backtester")
    parser.add_argument("--csv",      default="data/sample_data.csv", help="Path to OHLCV CSV file")
    parser.add_argument("--short",    type=int,   default=10,        help="Short MA window (days)")
    parser.add_argument("--long",     type=int,   default=30,        help="Long MA window (days)")
    parser.add_argument("--capital",  type=float, default=10_000.0,  help="Initial capital ($)")
    parser.add_argument("--size",     type=float, default=1.0,       help="Position size (fraction of cash, e.g. 1.0)")
    parser.add_argument("--comm",     type=float, default=0.001,     help="Commission rate (e.g. 0.001 = 0.1%%)")
    parser.add_argument("--slip",     type=float, default=0.001,     help="Slippage rate  (e.g. 0.001 = 0.1%%)")
    parser.add_argument("--no-plot",  action="store_true",           help="Skip plotting")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------

def save_results(portfolio, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)

    # Trade log
    trades_path = os.path.join(output_dir, "trades.csv")
    if portfolio.trades:
        trades_data = [
            {
                "entry_date":   t.entry_date,
                "exit_date":    t.exit_date,
                "entry_price":  t.entry_price,
                "exit_price":   t.exit_price,
                "shares":       t.shares,
                "pnl":          t.pnl,
                "return_pct":   t.return_pct,
            }
            for t in portfolio.trades
        ]
        pd.DataFrame(trades_data).to_csv(trades_path, index=False)
        print(f"  Trade log saved  → {trades_path}")
    else:
        print("  No trades executed — trades.csv not written.")

    # Equity curve
    equity_path = os.path.join(output_dir, "equity_curve.csv")
    pd.DataFrame(portfolio.equity_curve).to_csv(equity_path, index=False)
    print(f"  Equity curve saved → {equity_path}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(df: pd.DataFrame, portfolio, args):
    """
    Two-panel chart:
      Top panel : price with short/long MAs and buy/sell markers
      Bottom panel: equity curve
    """
    equity_df = pd.DataFrame(portfolio.equity_curve)
    equity_df["date"] = pd.to_datetime(equity_df["date"])

    # Pull buy and sell events from the signal column
    buys = df[df["signal"] == 1]
    sells = df[df["signal"] == -1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
    fig.suptitle("Moving Average Crossover Backtest", fontsize=14, fontweight="bold")

    # --- Top panel: price + MAs ---
    ax1.plot(df["Date"], df["Close"],    label="Close Price",       color="black",  linewidth=1.0)
    ax1.plot(df["Date"], df["short_ma"],
             label=f"Short MA ({args.short}d)", color="blue", linewidth=1.2, linestyle="--")
    ax1.plot(df["Date"], df["long_ma"],
             label=f"Long MA ({args.long}d)", color="orange", linewidth=1.2, linestyle="--")

    ax1.scatter(buys["Date"],  buys["Close"],  marker="^", color="green", s=80, zorder=5, label="Buy")
    ax1.scatter(sells["Date"], sells["Close"], marker="v", color="red",   s=80, zorder=5, label="Sell")

    ax1.set_ylabel("Price ($)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # --- Bottom panel: equity curve ---
    ax2.plot(equity_df["date"], equity_df["portfolio_value"], color="steelblue", linewidth=1.5)
    ax2.fill_between(equity_df["date"], equity_df["portfolio_value"],
                     equity_df["portfolio_value"].min(), alpha=0.15, color="steelblue")
    ax2.axhline(y=portfolio.initial_capital, color="gray", linestyle=":", linewidth=1, label="Starting Capital")
    ax2.set_ylabel("Portfolio Value ($)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    plot_path = "results/equity_curve.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    print(f"  Chart saved        → {plot_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print(f"\nLoading data from: {args.csv}")
    df = load_data(args.csv)
    print(f"  {len(df)} rows loaded  |  {df['Date'].min().date()} → {df['Date'].max().date()}")

    print(f"\nGenerating signals  (short={args.short}d, long={args.long}d) ...")
    df = generate_signals(df, short_window=args.short, long_window=args.long)
    num_buys = (df["signal"] == 1).sum()
    num_sells = (df["signal"] == -1).sum()
    print(f"  {num_buys} buy signal(s), {num_sells} sell signal(s) detected")

    print("\nRunning backtest ...")
    portfolio = run_backtest(
        df,
        initial_capital=args.capital,
        position_size=args.size,
        commission=args.comm,
        slippage=args.slip,
    )
    print(f"  {len(portfolio.trades)} trade(s) completed")

    # Metrics
    if portfolio.equity_curve:
        metrics = compute_metrics(portfolio.equity_curve, portfolio.trades)
        print_metrics(metrics)

    # Save CSV outputs
    print("Saving results ...")
    save_results(portfolio)

    # Plot
    if not args.no_plot and portfolio.equity_curve:
        print("Plotting ...")
        plot_results(df, portfolio, args)

    print("Done.\n")


if __name__ == "__main__":
    main()
