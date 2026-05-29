"""
engine.py
The backtesting engine — the main loop that replays historical data
and fires buy/sell orders based on strategy signals.
"""

import pandas as pd
from portfolio import Portfolio


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.
    Expected columns: Date, Open, High, Low, Close, Volume
    """
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    return df


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10_000.0,
    position_size: float = 1.0,
    commission: float = 0.001,
    slippage: float = 0.001,
) -> Portfolio:
    """
    Iterate through each row in df, execute trades based on the 'signal' column,
    and record daily portfolio value.

    Parameters
    ----------
    df             : Dataframe with OHLCV data AND a 'signal' column (from the strategy).
    initial_capital: Starting cash balance.
    position_size  : Fraction of available cash to deploy on each buy (1.0 = fully invested).
    commission     : Round-trip commission per trade as a fraction (e.g. 0.001 = 0.1%).
    slippage       : Price slippage as a fraction (e.g. 0.001 = 0.1%).

    Returns
    -------
    A Portfolio object with completed trades and equity curve.
    """
    portfolio = Portfolio(initial_capital, commission, slippage)

    for _, row in df.iterrows():
        date = row["Date"]
        close = row["Close"]
        signal = row["signal"]

        # --- Execute signal ---
        if signal == 1 and not portfolio.in_position:
            # Golden cross: buy
            portfolio.buy(date, close, position_size)

        elif signal == -1 and portfolio.in_position:
            # Death cross: sell
            portfolio.sell(date, close)

        # Record today's portfolio value regardless of whether a trade occurred
        portfolio.record_value(date, close)

    # If we're still holding at the end of the data, close the position at last price
    if portfolio.in_position:
        last_row = df.iloc[-1]
        portfolio.sell(last_row["Date"], last_row["Close"])

    return portfolio
