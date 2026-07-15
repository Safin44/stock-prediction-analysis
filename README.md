# Stock Prediction & Analysis

An automated Python pipeline that downloads historical stock data, engineers technical-indicator features, trains machine learning models to predict next-day price direction, backtests the strategy against a buy-and-hold baseline, and generates charts plus a Markdown summary report.

## Features

- **Automated data pipeline** — downloads and caches OHLCV data via `yfinance`
- **9 technical indicators** — SMA-10/30, EMA-10, RSI-14, MACD + signal, volatility, volume change, high-low range, close-to-SMA30
- **2 ML classification models** — Logistic Regression & Random Forest with chronological (non-shuffled) train/test split
- **Backtesting engine** — simulates a long/cash strategy with Sharpe ratio, max drawdown, and total return metrics
- **4 auto-generated charts** — price + SMA overlay, RSI, equity curves (strategy vs buy-and-hold), feature importance
- **Markdown reports** — per-ticker report with model evaluation and backtest comparison tables

## Tech Stack

| Component       | Library             |
|-----------------|---------------------|
| Data            | `pandas`, `yfinance`|
| ML              | `scikit-learn`      |
| Visualization   | `matplotlib`        |
| Testing         | `pytest`            |
| Language        | Python 3.10+        |

## Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/stock-prediction-analysis.git
cd stock-prediction-analysis

# Create a virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run the full pipeline for all configured tickers (AAPL, MSFT, GOOGL)
python main.py

# Run for a single ticker
python main.py --ticker AAPL
```

## Sample Output

After running the pipeline:

- **`data/AAPL.csv`** — cached OHLCV data
- **`output/charts/`** — 4 PNG charts per ticker:
  - `AAPL_price_sma.png` — Close price with SMA-10 & SMA-30 overlays
  - `AAPL_rsi.png` — RSI-14 with overbought/oversold reference lines
  - `AAPL_equity.png` — ML strategy vs buy-and-hold equity curves
  - `AAPL_feature_importance.png` — Random Forest feature importance
- **`output/reports/AAPL_report.md`** — Markdown report with model metrics and backtest comparison tables

## Project Structure

```
stock-prediction-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── config.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── model.py
│   ├── backtest.py
│   ├── visualize.py
│   └── report.py
├── tests/
│   ├── __init__.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_backtest.py
├── data/            (gitignored, auto-created)
└── output/          (gitignored, auto-created)
    ├── charts/
    └── reports/
```

## Running Tests

```bash
pytest -q
```

## Disclaimer

**For educational purposes only. Not financial advice.**
