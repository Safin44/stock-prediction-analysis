"""
Tests for the model module (src/model.py).

All tests use small synthetic DataFrames — no network calls.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import add_features, add_target
from src.model import split_data, train_models, get_predictions, evaluate_models, FEATURE_COLS


def _make_ready_df(n: int = 500) -> pd.DataFrame:
    """Create a synthetic DataFrame that has been through feature + target
    engineering, ready for model training."""
    np.random.seed(42)
    dates = pd.bdate_range(start="2021-01-01", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.2
    volume = np.random.randint(1_000_000, 10_000_000, size=n).astype(float)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df = add_features(df)
    df = add_target(df)
    return df


class TestSplitData:
    """Tests for split_data()."""

    def test_chronological_order_preserved(self) -> None:
        """Max train date must be strictly before min test date."""
        df = _make_ready_df()
        X_train, X_test, _, _ = split_data(df, test_size=0.2)
        assert X_train.index.max() < X_test.index.min()

    def test_split_sizes(self) -> None:
        """Train + test sizes must equal the full dataset length."""
        df = _make_ready_df()
        X_train, X_test, y_train, y_test = split_data(df, test_size=0.2)
        assert len(X_train) + len(X_test) == len(df)
        assert len(y_train) + len(y_test) == len(df)

    def test_no_data_leakage(self) -> None:
        """Train and test indices must not overlap."""
        df = _make_ready_df()
        X_train, X_test, _, _ = split_data(df, test_size=0.2)
        overlap = X_train.index.intersection(X_test.index)
        assert len(overlap) == 0


class TestTrainModels:
    """Tests for train_models() and get_predictions()."""

    def test_models_train_without_error(self) -> None:
        """Both models must train successfully on synthetic data."""
        df = _make_ready_df()
        X_train, _, y_train, _ = split_data(df, test_size=0.2)
        models = train_models(X_train, y_train)
        assert "LogisticRegression" in models
        assert "RandomForest" in models

    def test_predictions_are_binary(self) -> None:
        """Model predictions must be 0 or 1."""
        df = _make_ready_df()
        X_train, X_test, y_train, _ = split_data(df, test_size=0.2)
        models = train_models(X_train, y_train)
        for name, model in models.items():
            preds = get_predictions(model, X_test)
            assert set(np.unique(preds)).issubset({0, 1}), f"{name} produced non-binary predictions"

    def test_predictions_length(self) -> None:
        """Number of predictions must equal the test set length."""
        df = _make_ready_df()
        X_train, X_test, y_train, _ = split_data(df, test_size=0.2)
        models = train_models(X_train, y_train)
        for model in models.values():
            preds = get_predictions(model, X_test)
            assert len(preds) == len(X_test)


class TestEvaluateModels:
    """Tests for evaluate_models()."""

    def test_evaluation_returns_correct_metrics(self) -> None:
        """Evaluation DataFrame must contain accuracy, precision, recall, F1."""
        df = _make_ready_df()
        X_train, X_test, y_train, y_test = split_data(df, test_size=0.2)
        models = train_models(X_train, y_train)
        metrics = evaluate_models(models, X_test, y_test)
        for col in ["accuracy", "precision", "recall", "f1"]:
            assert col in metrics.columns, f"Missing metric column: {col}"

    def test_metrics_in_valid_range(self) -> None:
        """All metric values must be between 0 and 1."""
        df = _make_ready_df()
        X_train, X_test, y_train, y_test = split_data(df, test_size=0.2)
        models = train_models(X_train, y_train)
        metrics = evaluate_models(models, X_test, y_test)
        assert (metrics.values >= 0).all() and (metrics.values <= 1).all()
