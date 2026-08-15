"""
Load the saved pipeline and score one company.

Why this file exists:
  FastAPI should not retrain or re-implement preprocessing. It calls
  this module, which applies the exact pipeline fitted in src/train.py.

Input: a dict of X1..X64 values (None allowed → imputed inside the pipeline).
Output: prediction, risk level, probability, and SHAP top factors.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from src.config import (
    BACKGROUND_PATH,
    METADATA_PATH,
    PIPELINE_PATH,
    TOP_SHAP_FEATURES,
    TRAIN_MEDIANS_PATH,
)
from src.explain import local_factors, make_explainer, shap_values_for
from src.features import FEATURE_NAMES
from src.preprocessing import clean_features
from src.statement_inputs import (
    count_computed_ratios,
    factor_summary,
    statement_to_ratios,
)


@lru_cache(maxsize=1)
def load_artifacts():
    """Load model files once per process. Raises FileNotFoundError if untrained."""
    pipeline = joblib.load(PIPELINE_PATH)
    metadata = joblib.load(METADATA_PATH)
    background = joblib.load(BACKGROUND_PATH)
    medians = joblib.load(TRAIN_MEDIANS_PATH)
    explainer = make_explainer(pipeline, background)
    return pipeline, metadata, explainer, medians


def artifacts_available() -> bool:
    return PIPELINE_PATH.exists() and METADATA_PATH.exists() and BACKGROUND_PATH.exists()


def predict_company(feature_values: dict) -> dict:
    """
    Score one company.

    Input keys should be X1..X64. Missing keys / None become NaN and are
    filled by the training-set median inside the saved pipeline.
    """
    pipeline, metadata, explainer, medians = load_artifacts()
    row = {name: feature_values.get(name) for name in FEATURE_NAMES}
    X = clean_features(pd.DataFrame([row], columns=FEATURE_NAMES))

    probability = float(pipeline.predict_proba(X)[0, 1])
    threshold = float(metadata["threshold"])
    prediction = int(probability >= threshold)
    shap_row = shap_values_for(pipeline, explainer, X)[0]
    factors = local_factors(shap_row, X.iloc[0], medians, top_k=TOP_SHAP_FEATURES)

    return {
        "prediction": prediction,
        "risk_level": "High" if prediction == 1 else "Low",
        "probability": round(probability, 4),
        "threshold": threshold,
        "model": metadata["model_name"],
        "top_factors": [
            {
                "feature": item["feature"],
                "formula": item["formula"],
                "plain": item["plain"],
                "summary": factor_summary(item["level"], item["feature"]),
                "level": item["level"],
                "impact": item["impact"],
                "direction": item["direction"],
            }
            for item in factors
        ],
    }


def predict_from_statement(statement: dict) -> dict:
    """
    Layman path: raw statement amounts → ratios → same trained model.

    Input: total assets, debts, sales, profit, ...
    Output: the usual prediction plus how many ratios we could compute.
    """
    ratios = statement_to_ratios(statement)
    n_computed = count_computed_ratios(ratios)
    if n_computed == 0:
        raise ValueError("Enter at least one number from the company's accounts.")
    result = predict_company(ratios)
    result["n_ratios_from_your_numbers"] = n_computed
    result["note"] = (
        f"We turned your figures into {n_computed} financial checks. "
        "Anything you left blank used a typical value from the training companies."
    )
    return result
