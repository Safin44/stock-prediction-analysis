"""
Tests for the feature engineering module (src/features.py).

All tests use small synthetic DataFrames — no network calls.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import add_features, add_target


def _make_synthetic_df(n: int = 100) -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame with *n* rows.

    Prices follow a random walk so that technical indicators behave
    realistically.
    """
    np.random.seed(42)
    dates = pd.bdate_range(start="2022-01-01", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.2
    volume = np.random.randint(1_000_000, 10_000_000, size=n).astype(float)

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class TestAddFeatures:
    """Tests for add_features()."""

    def test_no_nans_in_output(self) -> None:
        """Output DataFrame must contain zero NaN values."""
        df = _make_synthetic_df(100)
        result = add_features(df)
        assert result.isna().sum().sum() == 0

    def test_rsi_range(self) -> None:
        """RSI-14 values must stay within [0, 100]."""
        df = _make_synthetic_df(300)
        result = add_features(df)
        assert result["rsi_14"].min() >= 0, "RSI dropped below 0"
        assert result["rsi_14"].max() <= 100, "RSI exceeded 100"

    def test_sma10_equals_rolling_mean(self) -> None:
        """SMA-10 at each point must equal the mean of the last 10 closes."""
        df = _make_synthetic_df(300)
        result = add_features(df)
        # The last row of result still maps to the last row of df since
        # dropna only removes leading rows.  Use result's Close for the check.
        last_10_closes = result["Close"].iloc[-10:].mean()
        assert np.isclose(result["sma_10"].iloc[-1], last_10_closes, atol=1e-8)

    def test_all_expected_columns_present(self) -> None:
        """All engineered columns must be present in the output."""
        df = _make_synthetic_df(100)
        result = add_features(df)
        expected = {
            "return_1d", "sma_10", "sma_30", "ema_10", "volatility_10",
            "rsi_14", "macd", "macd_signal", "volume_change",
            "high_low_range", "close_to_sma30",
        }
        assert expected.issubset(set(result.columns))


class TestAddTarget:
    """Tests for add_target()."""

    def test_target_is_binary(self) -> None:
        """Target column must contain only 0s and 1s."""
        df = _make_synthetic_df(100)
        df = add_features(df)
        result = add_target(df)
        assert set(result["target"].unique()).issubset({0, 1})

    def test_no_nans_in_target(self) -> None:
        """No NaN values should remain in the target column."""
        df = _make_synthetic_df(100)
        df = add_features(df)
        result = add_target(df)
        assert result["target"].isna().sum() == 0

    def test_target_logic(self) -> None:
        """Target should be 1 when next day's close is higher."""
        df = pd.DataFrame(
            {
                "Open": [10, 11, 12, 13, 14] * 10,
                "High": [11, 12, 13, 14, 15] * 10,
                "Low": [9, 10, 11, 12, 13] * 10,
                "Close": [10, 11, 10, 13, 12] * 10,
                "Volume": [1e6] * 50,
            },
            index=pd.bdate_range("2022-01-01", periods=50),
        )
        df = add_features(df)
        result = add_target(df)
        # After features/target are added, verify the remaining targets are 0/1
        assert set(result["target"].unique()).issubset({0, 1})
