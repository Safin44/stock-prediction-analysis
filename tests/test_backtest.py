"""
Tests for the backtesting module (src/backtest.py).

All tests use small synthetic DataFrames — no network calls.
"""

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest, compute_metrics, compare_strategies


def _make_test_df(n: int = 50) -> pd.DataFrame:
    """Create a minimal test DataFrame with a ``return_1d`` column."""
    np.random.seed(42)
    dates = pd.bdate_range(start="2023-01-01", periods=n)
    returns = np.random.randn(n) * 0.01  # small daily returns
    return pd.DataFrame({"return_1d": returns}, index=dates)


class TestRunBacktest:
    """Tests for run_backtest()."""

    def test_all_zero_predictions_flat_equity(self) -> None:
        """With all-zero predictions the strategy equity stays flat at
        initial capital (the portfolio is always in cash)."""
        df = _make_test_df(50)
        df.index.name = "Date"
        predictions = np.zeros(len(df), dtype=int)
        initial = 10_000.0
        result = run_backtest(df, predictions, initial)
        # Strategy equity should be flat (all values equal initial capital)
        np.testing.assert_array_almost_equal(
            result["strategy_equity"].values,
            np.full(len(df), initial),
        )

    def test_buyhold_matches_cumulative_returns(self) -> None:
        """Buy-and-hold curve must match cumulative returns from return_1d."""
        df = _make_test_df(50)
        df.index.name = "Date"
        predictions = np.ones(len(df), dtype=int)  # irrelevant for buy-hold
        initial = 10_000.0
        result = run_backtest(df, predictions, initial)

        # Manually compute expected buy-and-hold
        expected = [initial]
        for r in df["return_1d"].values[1:]:
            expected.append(expected[-1] * (1 + r))
        np.testing.assert_array_almost_equal(
            result["buyhold_equity"].values, expected, decimal=6
        )

    def test_output_has_correct_columns(self) -> None:
        """Backtest output must have strategy_equity and buyhold_equity."""
        df = _make_test_df(30)
        df.index.name = "Date"
        predictions = np.ones(len(df), dtype=int)
        result = run_backtest(df, predictions, 10_000.0)
        assert "strategy_equity" in result.columns
        assert "buyhold_equity" in result.columns


class TestComputeMetrics:
    """Tests for compute_metrics()."""

    def test_max_drawdown_is_non_positive(self) -> None:
        """Max drawdown must be ≤ 0 (it represents a decline)."""
        equity = pd.Series([100, 105, 103, 110, 95, 108])
        metrics = compute_metrics(equity)
        assert metrics["max_drawdown_pct"] <= 0

    def test_flat_equity_sharpe_is_zero(self) -> None:
        """A flat equity curve must yield Sharpe ratio of 0."""
        equity = pd.Series([100.0] * 20)
        metrics = compute_metrics(equity)
        assert metrics["sharpe_ratio"] == 0.0

    def test_total_return_correct(self) -> None:
        """Total return percent must match (end / start - 1) * 100."""
        equity = pd.Series([100.0, 120.0])
        metrics = compute_metrics(equity)
        assert np.isclose(metrics["total_return_pct"], 20.0)


class TestCompareStrategies:
    """Tests for compare_strategies()."""

    def test_comparison_has_both_columns(self) -> None:
        """Comparison DataFrame must have Strategy and BuyAndHold columns."""
        s = pd.Series([100, 110, 105])
        b = pd.Series([100, 108, 112])
        result = compare_strategies(s, b)
        assert "Strategy" in result.columns
        assert "BuyAndHold" in result.columns

    def test_comparison_has_all_metrics(self) -> None:
        """Comparison must include total_return, sharpe, and max_drawdown."""
        s = pd.Series([100, 110, 105])
        b = pd.Series([100, 108, 112])
        result = compare_strategies(s, b)
        for metric in ["total_return_pct", "sharpe_ratio", "max_drawdown_pct"]:
            assert metric in result.index, f"Missing metric: {metric}"
