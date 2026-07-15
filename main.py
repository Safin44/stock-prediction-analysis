"""
CLI entry point for the stock prediction & analysis pipeline.

Usage:
    python main.py                  # runs for all TICKERS in config
    python main.py --ticker AAPL    # runs for a single ticker
"""

import argparse
import sys

from config import (
    TICKERS,
    START_DATE,
    END_DATE,
    TEST_SIZE,
    INITIAL_CAPITAL,
)
from src.data_loader import download_data, clean_data
from src.features import add_features, add_target
from src.model import split_data, train_models, evaluate_models, get_predictions, FEATURE_COLS
from src.backtest import run_backtest, compare_strategies
from src.visualize import (
    plot_price_with_sma,
    plot_rsi,
    plot_equity_curves,
    plot_feature_importance,
)
from src.report import generate_report


def run_pipeline(ticker: str) -> None:
    """Execute the full prediction pipeline for a single ticker.

    Steps: download -> clean -> features -> target -> split -> train ->
    evaluate -> backtest -> charts -> report.

    Args:
        ticker: Stock ticker symbol (e.g. ``"AAPL"``).
    """
    print(f"\n{'='*60}")
    print(f"  Pipeline: {ticker}")
    print(f"{'='*60}")

    # 1. Download
    print(f"[{ticker}] Downloading data ...")
    raw_df = download_data(ticker, START_DATE, END_DATE)
    print(f"[{ticker}]   -> {len(raw_df)} rows downloaded.")

    # 2. Clean
    print(f"[{ticker}] Cleaning data ...")
    df = clean_data(raw_df)
    print(f"[{ticker}]   -> {len(df)} rows after cleaning.")

    # 3. Feature engineering
    print(f"[{ticker}] Engineering features ...")
    df = add_features(df)
    print(f"[{ticker}]   -> {len(df)} rows after feature engineering.")

    # 4. Target variable
    print(f"[{ticker}] Adding target variable ...")
    df = add_target(df)
    print(f"[{ticker}]   -> {len(df)} rows with target.")

    # 5. Train/test split
    print(f"[{ticker}] Splitting data (test_size={TEST_SIZE}) ...")
    X_train, X_test, y_train, y_test = split_data(df, TEST_SIZE)
    print(f"[{ticker}]   -> Train: {len(X_train)}, Test: {len(X_test)}")

    # 6. Train models
    print(f"[{ticker}] Training models ...")
    models = train_models(X_train, y_train)
    print(f"[{ticker}]   -> Trained: {', '.join(models.keys())}")

    # 7. Evaluate models
    print(f"[{ticker}] Evaluating models ...")
    metrics_df = evaluate_models(models, X_test, y_test)
    print(metrics_df.to_string())

    # 8. Backtest (using Random Forest predictions)
    print(f"[{ticker}] Running backtest (RandomForest) ...")
    rf_model = models["RandomForest"]
    predictions = get_predictions(rf_model, X_test)

    # Build the test DataFrame with the date index for backtesting
    df_test = df.iloc[int(len(df) * (1 - TEST_SIZE)):].copy()
    backtest_df = run_backtest(df_test, predictions, INITIAL_CAPITAL)
    comparison_df = compare_strategies(
        backtest_df["strategy_equity"], backtest_df["buyhold_equity"]
    )
    print(comparison_df.to_string())

    # 9. Generate charts
    print(f"[{ticker}] Generating charts ...")
    plot_price_with_sma(df, ticker)
    plot_rsi(df, ticker)
    plot_equity_curves(backtest_df, ticker)
    plot_feature_importance(rf_model, FEATURE_COLS, ticker)
    print(f"[{ticker}]   -> 4 charts saved.")

    # 10. Generate report
    print(f"[{ticker}] Generating report ...")
    report_path = generate_report(ticker, metrics_df, comparison_df)
    print(f"[{ticker}]   -> Report saved to {report_path}")

    print(f"\n[{ticker}] DONE - Pipeline complete.")


def main() -> None:
    """Parse CLI arguments and run the pipeline."""
    parser = argparse.ArgumentParser(
        description="Automated Stock Prediction & Analysis Pipeline"
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Run the pipeline for a single ticker (e.g. AAPL). "
             "If omitted, all tickers in config.TICKERS are processed.",
    )
    args = parser.parse_args()

    tickers = [args.ticker] if args.ticker else TICKERS

    for ticker in tickers:
        try:
            run_pipeline(ticker)
        except Exception as exc:
            print(f"\n[{ticker}] FAILED: {exc}", file=sys.stderr)

    print("\n" + "=" * 60)
    print("  All pipelines finished.")
    print("=" * 60)


if __name__ == "__main__":
    main()
