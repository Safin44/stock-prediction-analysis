"""
Backtesting module: strategy simulation and performance metrics.
"""

import numpy as np
import pandas as pd


def run_backtest(
    df_test: pd.DataFrame,
    predictions: np.ndarray,
    initial_capital: float,
) -> pd.DataFrame:
    """Simulate a long/cash strategy based on model predictions.

    Strategy rule:
        If ``prediction == 1`` the portfolio is fully invested for the next
        day (earns that day's ``return_1d``); otherwise it stays in cash.

    A buy-and-hold equity curve is computed alongside for comparison.

    Args:
        df_test: Test-period DataFrame containing at least ``return_1d``.
        predictions: Array of binary signals aligned to ``df_test`` rows.
        initial_capital: Starting portfolio value.

    Returns:
        DataFrame with columns ``strategy_equity`` and ``buyhold_equity``
        indexed by date.
    """
    df = df_test.copy()
    df = df.reset_index()
    returns = df["return_1d"].values

    strategy_equity = np.empty(len(df))
    buyhold_equity = np.empty(len(df))

    strategy_equity[0] = initial_capital
    buyhold_equity[0] = initial_capital

    for i in range(1, len(df)):
        # Strategy: previous day's prediction determines today's exposure
        if predictions[i - 1] == 1:
            strategy_equity[i] = strategy_equity[i - 1] * (1 + returns[i])
        else:
            strategy_equity[i] = strategy_equity[i - 1]

        # Buy and hold
        buyhold_equity[i] = buyhold_equity[i - 1] * (1 + returns[i])

    result = pd.DataFrame(
        {
            "strategy_equity": strategy_equity,
            "buyhold_equity": buyhold_equity,
        },
        index=df["Date"] if "Date" in df.columns else df.index,
    )
    return result


def compute_metrics(equity_curve: pd.Series) -> dict[str, float]:
    """Compute performance metrics for an equity curve.

    Args:
        equity_curve: Series of portfolio values over time.

    Returns:
        Dictionary with ``total_return_pct``, ``sharpe_ratio``
        (annualized, 252 trading days, risk-free = 0), and
        ``max_drawdown_pct``.
    """
    total_return_pct = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100

    # Daily returns from equity curve
    daily_returns = equity_curve.pct_change().dropna()

    if daily_returns.std() == 0:
        sharpe_ratio = 0.0
    else:
        sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)

    # Max drawdown
    cumulative_max = equity_curve.cummax()
    drawdown = (equity_curve - cumulative_max) / cumulative_max
    max_drawdown_pct = drawdown.min() * 100

    return {
        "total_return_pct": total_return_pct,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown_pct,
    }


def compare_strategies(
    strategy_curve: pd.Series,
    buyhold_curve: pd.Series,
) -> pd.DataFrame:
    """Compare strategy and buy-and-hold metrics side by side.

    Args:
        strategy_curve: Equity series for the ML strategy.
        buyhold_curve: Equity series for buy-and-hold.

    Returns:
        DataFrame with metrics as rows and strategies as columns.
    """
    strategy_metrics = compute_metrics(strategy_curve)
    buyhold_metrics = compute_metrics(buyhold_curve)

    return pd.DataFrame(
        {"Strategy": strategy_metrics, "BuyAndHold": buyhold_metrics}
    )
