"""
strategies/moving_average_crossover.py

Moving Average Crossover Strategy
----------------------------------
Signal logic:
  - BUY  when the short-term SMA crosses ABOVE the long-term SMA (golden cross)
  - SELL when the short-term SMA crosses BELOW the long-term SMA (death cross)

The strategy adds two columns to the dataframe:
  - 'signal': +1 (buy), -1 (sell), 0 (hold)
  - 'short_ma' / 'long_ma': the two moving averages (useful for plotting)
"""

import pandas as pd


def generate_signals(df: pd.DataFrame, short_window: int = 10, long_window: int = 30) -> pd.DataFrame:
    """
    Compute moving averages and produce a signal column.

    Parameters
    ----------
    df           : OHLCV dataframe with a 'Close' column.
    short_window : Lookback period for the short (fast) moving average.
    long_window  : Lookback period for the long (slow) moving average.

    Returns
    -------
    The same dataframe with new columns: short_ma, long_ma, signal.
    """
    df = df.copy()

    # Simple moving averages on the closing price
    df["short_ma"] = df["Close"].rolling(window=short_window).mean()
    df["long_ma"] = df["Close"].rolling(window=long_window).mean()

    # 'position' = 1 when short MA is above long MA, else 0
    # This tells us whether we *should* be in the market on a given day.
    df["position"] = 0
    df.loc[df["short_ma"] > df["long_ma"], "position"] = 1

    # 'signal' captures only the day the crossover happens:
    #   +1 = short just crossed above long  → BUY
    #   -1 = short just crossed below long  → SELL
    #    0 = no crossover today             → HOLD
    df["signal"] = df["position"].diff()

    # The first row after diff() is NaN — set it to 0 (no action)
    df["signal"] = df["signal"].fillna(0).astype(int)

    return df
