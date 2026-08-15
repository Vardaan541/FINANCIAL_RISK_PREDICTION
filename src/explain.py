"""
SHAP explanations for the final model.

Why this file exists:
  A probability without reasons is hard to trust in finance. SHAP
  estimates how much each financial ratio pushed a prediction up
  (higher bankruptcy risk) or down (more protective).

Input: a fitted sklearn Pipeline, a feature table, optional medians.
Output: global importance list, or local top factors for one company.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.features import FEATURE_NAMES, describe_feature
from src.preprocessing import transform_until_model


def _positive_class_shap(raw_values, n_rows: int, n_features: int) -> np.ndarray:
    """
    SHAP returns different shapes for trees vs linear models.

    We always want an array of shape (n_rows, n_features) for class 1
    (bankruptcy). Positive values increase predicted bankruptcy risk.
    """
    values = raw_values
    if isinstance(values, list):
        values = values[1] if len(values) == 2 else values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        # (rows, features, classes) — take the bankrupt class
        values = values[:, :, 1]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape != (n_rows, n_features):
        values = values.reshape(n_rows, n_features)
    return values


def make_explainer(pipeline, background: pd.DataFrame):
    """
    TreeExplainer for Random Forest / XGBoost (fast, exact-ish).
    LinearExplainer for logistic regression.

    Input: fitted pipeline and a small background sample (already cleaned).
    Output: a SHAP explainer bound to the inner classifier.
    """
    model = pipeline.named_steps["model"]
    model_name = type(model).__name__.lower()
    X_bg = transform_until_model(pipeline, background)

    if "logistic" in model_name:
        return shap.LinearExplainer(model, X_bg)
    return shap.TreeExplainer(model)


def shap_values_for(pipeline, explainer, X: pd.DataFrame) -> np.ndarray:
    Xt = transform_until_model(pipeline, X)
    raw = explainer.shap_values(Xt)
    return _positive_class_shap(raw, n_rows=len(X), n_features=Xt.shape[1])


def global_importance(shap_matrix: np.ndarray, feature_names=None) -> list[dict]:
    """Mean |SHAP| per feature — what the model uses overall."""
    names = list(feature_names or FEATURE_NAMES)
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    rows = []
    for name, value in zip(names, mean_abs):
        info = describe_feature(name)
        rows.append(
            {
                "feature": name,
                "formula": info["formula"],
                "plain": info["plain"],
                "group": info["group"],
                "mean_abs_shap": float(value),
                "label": f"{name}: {info['formula']}",
            }
        )
    rows.sort(key=lambda item: item["mean_abs_shap"], reverse=True)
    return rows


def local_factors(
    shap_row: np.ndarray,
    feature_values: pd.Series,
    medians: pd.Series,
    top_k: int = 8,
) -> list[dict]:
    """
    Top contributors for ONE company.

    'High' / 'Low' is relative to the training-set median of that ratio,
    not a hard-coded accounting rule. The sign of SHAP says whether that
    value increased or decreased predicted bankruptcy risk.
    """
    names = list(feature_values.index)
    order = np.argsort(np.abs(shap_row))[::-1][:top_k]
    factors = []
    for idx in order:
        name = names[int(idx)]
        info = describe_feature(name)
        value = feature_values[name]
        median = medians[name] if name in medians.index else np.nan
        shap_value = float(shap_row[int(idx)])
        if pd.isna(value):
            level = "Missing"
        elif pd.isna(median):
            level = "Observed"
        elif float(value) >= float(median):
            level = "High"
        else:
            level = "Low"
        factors.append(
            {
                "feature": name,
                "formula": info["formula"],
                "plain": info["plain"],
                "value": None if pd.isna(value) else float(value),
                "level": level,
                "impact": round(shap_value, 6),
                "direction": "increases_risk" if shap_value > 0 else "decreases_risk",
            }
        )
    return factors
