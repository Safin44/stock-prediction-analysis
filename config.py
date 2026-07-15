"""
Configuration constants for the stock prediction & analysis pipeline.
"""

TICKERS = ["AAPL", "MSFT", "GOOGL"]
START_DATE = "2018-01-01"
END_DATE = None            # None = today
TEST_SIZE = 0.2            # chronological split, NOT random
DATA_DIR = "data"
OUTPUT_DIR = "output"
CHART_DIR = "output/charts"
REPORT_DIR = "output/reports"
RANDOM_STATE = 42
INITIAL_CAPITAL = 10_000.0
