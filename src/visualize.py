"""
Visualization module: generate and save PNG charts.
"""

import os
from typing import Any

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

from config import CHART_DIR


def _ensure_chart_dir() -> None:
    """Create the chart output directory if it doesn't exist."""
    os.makedirs(CHART_DIR, exist_ok=True)


def plot_price_with_sma(df: pd.DataFrame, ticker: str) -> str:
    """Plot Close price with SMA-10 and SMA-30 overlays.

    Args:
        df: DataFrame with ``Close``, ``sma_10``, ``sma_30`` columns.
        ticker: Ticker symbol used for the title and filename.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_chart_dir()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df["Close"], label="Close", linewidth=1.2)
    ax.plot(df.index, df["sma_10"], label="SMA-10", linewidth=1.0, linestyle="--")
    ax.plot(df.index, df["sma_30"], label="SMA-30", linewidth=1.0, linestyle="--")
    ax.set_title(f"{ticker} — Close Price with SMA-10 & SMA-30")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    filepath = os.path.join(CHART_DIR, f"{ticker}_price_sma.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_rsi(df: pd.DataFrame, ticker: str) -> str:
    """Plot RSI-14 with overbought (70) and oversold (30) reference lines.

    Args:
        df: DataFrame with an ``rsi_14`` column.
        ticker: Ticker symbol used for the title and filename.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_chart_dir()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["rsi_14"], label="RSI-14", color="purple", linewidth=1.0)
    ax.axhline(70, color="red", linestyle="--", linewidth=0.8, label="Overbought (70)")
    ax.axhline(30, color="green", linestyle="--", linewidth=0.8, label="Oversold (30)")
    ax.set_title(f"{ticker} — RSI-14")
    ax.set_xlabel("Date")
    ax.set_ylabel("RSI")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(True, alpha=0.3)
    filepath = os.path.join(CHART_DIR, f"{ticker}_rsi.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_equity_curves(backtest_df: pd.DataFrame, ticker: str) -> str:
    """Plot strategy vs. buy-and-hold equity curves.

    Args:
        backtest_df: DataFrame with ``strategy_equity`` and ``buyhold_equity``.
        ticker: Ticker symbol used for the title and filename.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_chart_dir()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        backtest_df.index,
        backtest_df["strategy_equity"],
        label="ML Strategy",
        linewidth=1.2,
    )
    ax.plot(
        backtest_df.index,
        backtest_df["buyhold_equity"],
        label="Buy & Hold",
        linewidth=1.2,
        linestyle="--",
    )
    ax.set_title(f"{ticker} — Equity Curves: Strategy vs Buy & Hold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (USD)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    filepath = os.path.join(CHART_DIR, f"{ticker}_equity.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_feature_importance(
    model: Any,
    feature_names: list[str],
    ticker: str,
) -> str:
    """Plot horizontal bar chart of Random Forest feature importances.

    Args:
        model: Fitted ``RandomForestClassifier`` (must have
            ``feature_importances_`` attribute).
        feature_names: List of feature column names.
        ticker: Ticker symbol used for the title and filename.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_chart_dir()
    importances = model.feature_importances_
    sorted_idx = importances.argsort()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color="teal",
    )
    ax.set_title(f"{ticker} — Random Forest Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.legend(["Importance"], loc="lower right")
    ax.grid(True, axis="x", alpha=0.3)
    filepath = os.path.join(CHART_DIR, f"{ticker}_feature_importance.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath
