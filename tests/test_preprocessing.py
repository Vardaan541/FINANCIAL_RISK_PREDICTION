"""
Tests for missing-value handling and leakage-safe cleaning.

Why this file exists:
  Confirms we do not drop rows just because a ratio is missing, and that
  infinities become NaN before the imputer runs.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from src.features import FEATURE_NAMES
from src.preprocessing import PercentileClipper, clean_features, build_logistic_pipeline


def _frame_with(overrides: dict) -> pd.DataFrame:
    row = {name: 0.1 for name in FEATURE_NAMES}
    row.update(overrides)
    return pd.DataFrame([row])


def test_infinities_become_missing():
    X = _frame_with({"X2": np.inf, "X10": -np.inf})
    cleaned = clean_features(X)
    assert pd.isna(cleaned.loc[0, "X2"])
    assert pd.isna(cleaned.loc[0, "X10"])
    assert len(cleaned) == 1


def test_non_numeric_becomes_missing():
    X = _frame_with({"X1": "not-a-number"})
    cleaned = clean_features(X)
    assert pd.isna(cleaned.loc[0, "X1"])


def test_missing_rows_are_not_dropped():
    X = _frame_with({"X37": np.nan, "X27": np.nan})
    cleaned = clean_features(X)
    assert len(cleaned) == 1
    assert cleaned.isna().sum().sum() == 2


def test_median_imputer_fills_nan_from_training_only():
    """The imputer must learn the median from the matrix it is fitted on."""
    train = pd.DataFrame({"a": [1.0, 3.0, np.nan]})
    test = pd.DataFrame({"a": [np.nan]})
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train)
    filled = imputer.transform(test)
    assert filled[0, 0] == 2.0


def test_percentile_clipper_fits_on_train_only():
    clipper = PercentileClipper(lower=0.0, upper=100.0)
    train = np.array([[1.0], [2.0], [3.0], [1000.0]])
    clipper.fit(train)
    clipped = clipper.transform(np.array([[5000.0]]))
    assert clipped[0, 0] <= 1000.0


def test_logistic_pipeline_accepts_missing_and_predicts_proba():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, 64)), columns=FEATURE_NAMES)
    X.iloc[0, 0] = np.nan
    y = pd.Series([0] * 30 + [1] * 10)
    pipeline = build_logistic_pipeline(n_negative=30, n_positive=10)
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X.iloc[:3])
    assert proba.shape == (3, 2)
    assert np.all((proba >= 0) & (proba <= 1))
