"""
Model training, evaluation, and prediction module.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from config import RANDOM_STATE


# Feature columns: all engineered columns from features.py (exclude raw OHLCV and target)
FEATURE_COLS = [
    "return_1d",
    "sma_10",
    "sma_30",
    "ema_10",
    "volatility_10",
    "rsi_14",
    "macd",
    "macd_signal",
    "volume_change",
    "high_low_range",
    "close_to_sma30",
]


def split_data(
    df: pd.DataFrame, test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Chronological train/test split (no shuffling).

    The first ``1 - test_size`` fraction of rows become the training set and
    the remaining rows become the test set.

    Args:
        df: Full DataFrame including feature columns and ``target``.
        test_size: Fraction of data to use for testing (e.g. 0.2).

    Returns:
        Tuple of ``(X_train, X_test, y_train, y_test)``.
    """
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    X_train = train[FEATURE_COLS]
    X_test = test[FEATURE_COLS]
    y_train = train["target"]
    y_test = test["target"]

    return X_train, X_test, y_train, y_test


def train_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, Any]:
    """Train Logistic Regression and Random Forest classifiers.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        Dictionary mapping model name to fitted estimator.
    """
    models: dict[str, Any] = {}

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train, y_train)
    models["LogisticRegression"] = lr

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=5, random_state=RANDOM_STATE
    )
    rf.fit(X_train, y_train)
    models["RandomForest"] = rf

    return models


def evaluate_models(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate models on the test set.

    Args:
        models: Dictionary mapping model name to fitted estimator.
        X_test: Test feature matrix.
        y_test: Test target vector.

    Returns:
        DataFrame with accuracy, precision, recall, and F1 per model.
    """
    rows: list[dict[str, Any]] = []
    for name, model in models.items():
        preds = model.predict(X_test)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds, zero_division=0),
                "recall": recall_score(y_test, preds, zero_division=0),
                "f1": f1_score(y_test, preds, zero_division=0),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def get_predictions(model: Any, X_test: pd.DataFrame) -> np.ndarray:
    """Return binary predictions from *model* on *X_test*.

    Args:
        model: A fitted scikit-learn classifier.
        X_test: Test feature matrix.

    Returns:
        NumPy array of binary predictions (0 or 1).
    """
    return model.predict(X_test)
