"""
Tests for prediction output format.

Why this file exists:
  The API and dashboard depend on a stable JSON shape. These tests use
  the real saved pipeline when it exists (after `python -m src.train`).
"""

import pytest

from src.predict import artifacts_available, predict_company, predict_from_statement
from src.features import FEATURE_NAMES


pytestmark = pytest.mark.skipif(
    not artifacts_available(),
    reason="Train the model first: python -m src.train",
)


def test_prediction_keys_and_types():
    values = {name: 0.1 for name in FEATURE_NAMES}
    result = predict_company(values)
    assert set(result) >= {"prediction", "risk_level", "probability", "top_factors"}
    assert result["prediction"] in (0, 1)
    assert result["risk_level"] in ("High", "Low")
    assert 0.0 <= result["probability"] <= 1.0
    assert len(result["top_factors"]) > 0
    factor = result["top_factors"][0]
    assert "feature" in factor and "impact" in factor
    assert factor["direction"] in ("increases_risk", "decreases_risk")


def test_missing_features_are_imputed_not_rejected():
    result = predict_company({})
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["probability"] <= 1.0


def test_predict_from_statement_uses_same_model():
    result = predict_from_statement(
        {
            "total_assets": 50000,
            "total_liabilities": 20000,
            "sales": 30000,
            "net_profit": 4000,
            "operating_profit": 5000,
            "financial_expenses": 500,
        }
    )
    assert result["prediction"] in (0, 1)
    assert result["n_ratios_from_your_numbers"] >= 5
    assert "summary" in result["top_factors"][0]
