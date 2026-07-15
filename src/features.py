"""
Feature engineering module: technical indicators and target variable.
"""

import pandas as pd
import numpy as np


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered technical-indicator columns to *df*.

    Columns added:
        * ``return_1d`` — daily percent change of Close
        * ``sma_10``, ``sma_30`` — simple moving averages
        * ``ema_10`` — 10-day exponential moving average
        * ``volatility_10`` — 10-day rolling std of ``return_1d``
        * ``rsi_14`` — 14-day Relative Strength Index (manual implementation)
        * ``macd``, ``macd_signal`` — MACD (12/26 EMA) and 9-day signal line
        * ``volume_change`` — daily percent change of Volume
        * ``high_low_range`` — ``(High - Low) / Close``
        * ``close_to_sma30`` — ``Close / sma_30 - 1``

    NaN rows created by rolling windows are dropped before returning.

    Args:
        df: DataFrame with at least ``Open, High, Low, Close, Volume``.

    Returns:
        DataFrame with all original and engineered columns, NaN rows removed.
    """
    df = df.copy()

    # 1. Daily percent change of Close
    df["return_1d"] = df["Close"].pct_change()

    # 2. Simple moving averages
    df["sma_10"] = df["Close"].rolling(window=10).mean()
    df["sma_30"] = df["Close"].rolling(window=30).mean()

    # 3. Exponential moving average
    df["ema_10"] = df["Close"].ewm(span=10, adjust=False).mean()

    # 4. 10-day rolling std of return_1d
    df["volatility_10"] = df["return_1d"].rolling(window=10).std()

    # 5. RSI-14 (manual implementation)
    df["rsi_14"] = _compute_rsi(df["Close"], period=14)

    # 6. MACD and signal line
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    # 7. Volume percent change
    df["volume_change"] = df["Volume"].pct_change()

    # 8. High-low range normalised by close
    df["high_low_range"] = (df["High"] - df["Low"]) / df["Close"]

    # 9. Close relative to SMA-30
    df["close_to_sma30"] = df["Close"] / df["sma_30"] - 1

    # Drop NaN rows created by rolling windows
    df = df.dropna()
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary ``target`` column: 1 if next day's Close > today's Close, else 0.

    NaN rows (the last row, which has no next-day data) are dropped.

    Args:
        df: DataFrame with a ``Close`` column.

    Returns:
        DataFrame with an added ``target`` column, NaN rows removed.
    """
    df = df.copy()
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    # The last row will have NaN target — drop it
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)
    return df


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Relative Strength Index manually using pandas.

    Uses Wilder's smoothing method (exponential moving average) after an
    initial SMA seed.  The heavy loop is performed on NumPy arrays to
    avoid issues with pandas copy-on-write semantics.

    Args:
        series: Price series (typically Close).
        period: Look-back window (default 14).

    Returns:
        RSI as a pandas Series.
    """
    delta = series.diff().to_numpy()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.full(len(series), np.nan)
    avg_loss = np.full(len(series), np.nan)

    # SMA seed
    avg_gain[period] = gain[1 : period + 1].mean()
    avg_loss[period] = loss[1 : period + 1].mean()

    # Wilder smoothing
    for i in range(period + 1, len(series)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

    return pd.Series(rsi, index=series.index, name="rsi_14")
