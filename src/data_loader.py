"""
Data loader module: downloads and caches OHLCV data via yfinance.
"""

import os
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import DATA_DIR


def download_data(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    """Download OHLCV data for *ticker* using yfinance.

    If a cache CSV exists in ``DATA_DIR`` and is less than 1 day old, the
    cached file is loaded instead of making a network request.

    Args:
        ticker: Stock ticker symbol (e.g. ``"AAPL"``).
        start: Start date string in ``YYYY-MM-DD`` format.
        end: End date string or ``None`` for today.

    Returns:
        A DataFrame indexed by date with columns
        ``Open, High, Low, Close, Volume``.

    Raises:
        ValueError: If yfinance returns an empty DataFrame for the ticker.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = Path(DATA_DIR) / f"{ticker}.csv"

    # Use cache if it exists and is less than 1 day old
    if cache_path.exists():
        age_seconds = time.time() - cache_path.stat().st_mtime
        if age_seconds < 86_400:  # 24 hours
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return df

    # Download fresh data
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    # Flatten MultiIndex columns if present (yfinance >= 0.2.31)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep only the columns we need
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index.name = "Date"

    # Cache to CSV
    df.to_csv(cache_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean an OHLCV DataFrame.

    * Drops duplicate index entries.
    * Forward-fills missing values.
    * Drops any remaining NaN rows.
    * Sorts by date ascending.

    Args:
        df: Raw OHLCV DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index(ascending=True)
    df = df.ffill()
    df = df.dropna()
    return df
