"""
Report generation module: Markdown summary reports.
"""

import os
from datetime import datetime

import pandas as pd

from config import REPORT_DIR


def generate_report(
    ticker: str,
    model_metrics_df: pd.DataFrame,
    backtest_comparison_df: pd.DataFrame,
) -> str:
    """Generate a Markdown report for a single ticker.

    The report includes the ticker, date range, model evaluation table,
    backtest comparison table, and a generated timestamp.  It is saved to
    ``output/reports/{ticker}_report.md``.

    Args:
        ticker: Stock ticker symbol.
        model_metrics_df: DataFrame from ``evaluate_models`` with accuracy,
            precision, recall, and F1 per model.
        backtest_comparison_df: DataFrame from ``compare_strategies`` with
            strategy vs. buy-and-hold metrics.

    Returns:
        The file path of the generated report.
    """
    os.makedirs(REPORT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = [
        f"# Stock Prediction Report — {ticker}",
        "",
        f"**Generated:** {timestamp}",
        "",
        "---",
        "",
        "## Model Evaluation",
        "",
        model_metrics_df.to_markdown(),
        "",
        "---",
        "",
        "## Backtest Comparison",
        "",
        backtest_comparison_df.to_markdown(),
        "",
        "---",
        "",
        "*Disclaimer: For educational purposes only. Not financial advice.*",
        "",
    ]

    report_text = "\n".join(lines)
    filepath = os.path.join(REPORT_DIR, f"{ticker}_report.md")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report_text)

    return filepath
