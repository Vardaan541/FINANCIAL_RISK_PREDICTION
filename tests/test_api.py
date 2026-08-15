"""
API tests: health, valid prediction, and invalid input.

Why this file exists:
  Confirms the FastAPI contract the dashboard relies on.
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.predict import artifacts_available
from src.features import FEATURE_NAMES

client = TestClient(app)


def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body


def test_predict_rejects_unknown_field():
    response = client.post("/predict", json={"not_a_ratio": 1.0})
    assert response.status_code == 422


def test_predict_rejects_non_numeric():
    response = client.post("/predict", json={"total_assets": "abc"})
    assert response.status_code == 422


def test_predict_rejects_empty_body():
    response = client.post("/predict", json={})
    assert response.status_code == 422


@pytest.mark.skipif(not artifacts_available(), reason="Train the model first")
def test_predict_from_simple_accounts():
    payload = {
        "total_assets": 100000,
        "total_liabilities": 80000,
        "current_assets": 20000,
        "short_term_liabilities": 25000,
        "inventory": 8000,
        "cash": 2000,
        "sales": 40000,
        "net_profit": -3000,
        "operating_profit": -1000,
        "financial_expenses": 4000,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["risk_level"] in ("High", "Low")
    assert 0 <= body["probability"] <= 1
    assert body["n_ratios_from_your_numbers"] >= 8
    assert isinstance(body["top_factors"], list)
    assert "summary" in body["top_factors"][0]


@pytest.mark.skipif(not artifacts_available(), reason="Train the model first")
def test_predict_ratios_endpoint():
    payload = {name: 0.2 for name in FEATURE_NAMES}
    payload["X2"] = 0.8
    payload["X10"] = 0.2
    response = client.post("/predict/ratios", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert "feature" in body["top_factors"][0]
    assert "impact" in body["top_factors"][0]
