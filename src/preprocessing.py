"""
Preprocessing helpers and sklearn pipelines.

Why this file exists:
  Financial ratios contain missing values, infinities (divide-by-zero),
  and mixed dtypes. Any statistic learned from data (median, mean, scale)
  must be fit on TRAIN only, otherwise we leak test information.

Input: raw feature DataFrame X and (for pipeline builders) the training y.
Output: cleaned X, or an sklearn Pipeline ready to fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.features import FEATURE_NAMES


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Convert columns to numeric and turn infinities into missing values.

    This step does NOT learn from the data (no means/medians), so it is
    safe to run before the train/test split. We do not drop rows here:
    many ratios are missing for valid reasons (e.g. X37 when long-term
    debt is zero). Imputation happens later, inside the sklearn pipeline.
    """
    cleaned = X.copy()
    for column in FEATURE_NAMES:
        if column not in cleaned.columns:
            cleaned[column] = np.nan
    cleaned = cleaned[FEATURE_NAMES]
    cleaned = cleaned.apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    return cleaned


class PercentileClipper(BaseEstimator, TransformerMixin):
    """
    Winsorize each column at the training-set 1st and 99th percentiles.

    Why: a few accounting ratios are enormous (divide-by-near-zero). Those
    outliers can overflow logistic regression even after StandardScaler.
    Trees ignore raw magnitude, so this step is used only in the LR pipeline.
    The percentiles are learned on TRAIN only — no test leakage.
    """

    def __init__(self, lower: float = 1.0, upper: float = 99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(np.asarray(X, dtype=float), self.lower, axis=0)
        self.hi_ = np.nanpercentile(np.asarray(X, dtype=float), self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def build_logistic_pipeline(n_negative: int, n_positive: int) -> Pipeline:
    """
    Baseline model pipeline.

    Median imputation: robust to the heavy tails of financial ratios.
    PercentileClipper: tames extreme outliers before the linear model.
    StandardScaler: logistic regression uses a linear combination of
    features, so different ratio scales would otherwise dominate the fit.
    class_weight='balanced': up-weights the rare bankrupt class without
    synthesizing fake companies (we avoid SMOTE for that reason).
    """
    # n_negative / n_positive is unused here but kept so all builders
    # share the same signature for the training script.
    _ = (n_negative, n_positive)
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", PercentileClipper(1.0, 99.0)),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    C=1.0,
                    # liblinear is a standard binary solver and avoids
                    # numerical overflow we saw with lbfgs on extreme ratios.
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(n_negative: int, n_positive: int) -> Pipeline:
    """
    Nonlinear tree baseline.

    Trees do not need feature scaling (splits are order-based).
    max_depth and min_samples_leaf are kept modest to limit overfitting
    on an imbalanced tabular set. class_weight='balanced' again.
    """
    _ = (n_negative, n_positive)
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=8,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(n_negative: int, n_positive: int) -> Pipeline:
    """
    Strong tabular model (final candidate, still selected by validation).

    scale_pos_weight = n_neg / n_pos tells XGBoost the bankrupt class is
    rare, so mistakes on it cost more. subsample/colsample reduce
    overfitting. We still impute so the three models see the same
    missing-value policy (XGBoost can handle NaN, LR cannot).
    """
    pos = max(int(n_positive), 1)
    scale_pos_weight = float(n_negative) / float(pos)
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                    tree_method="hist",
                ),
            ),
        ]
    )


def transform_until_model(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply every pipeline step except the final classifier. Used by SHAP."""
    Xt = X
    for _name, step in pipeline.steps[:-1]:
        Xt = step.transform(Xt)
    return Xt


def make_column_transformer_example() -> ColumnTransformer:
    """
    Kept as a teaching helper: all 64 features are numeric, so a
    ColumnTransformer is optional. The training pipelines above use a
    plain Pipeline because every column gets the same treatment.
    """
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                FEATURE_NAMES,
            )
        ],
        remainder="drop",
    )
