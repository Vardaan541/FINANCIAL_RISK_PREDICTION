"""
Train Logistic Regression, Random Forest, and XGBoost, then pick one.

Why this file exists:
  This is the main experiment script. It enforces the interview story:
  real data → preprocess without leakage → baseline → trees → XGBoost →
  compare on validation → test the winner once → SHAP → save artifacts.

Run from the project root:
  python -m src.train

Input: UCI 3-year Polish bankruptcy data (downloaded if needed).
Output: saved pipeline, metrics JSON, plots, sample companies for the UI.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BACKGROUND_PATH,
    COMPARISON_PATH,
    METRICS_PATH,
    MODELS_DIR,
    METADATA_PATH,
    PIPELINE_PATH,
    PLOTS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    SAMPLES_PATH,
    SHAP_BACKGROUND_SIZE,
    SHAP_GLOBAL_PATH,
    SHAP_GLOBAL_SAMPLE_SIZE,
    TEST_SIZE,
    TOP_SHAP_FEATURES,
    TRAIN_MEDIANS_PATH,
    VAL_SIZE,
)
from src.data_loader import dataset_summary, load_dataset, split_xy
from src.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr,
    plot_roc,
    save_comparison_table,
    save_json,
    tune_threshold,
)
from src.explain import (
    global_importance,
    local_factors,
    make_explainer,
    shap_values_for,
)
from src.features import FEATURE_NAMES
from src.preprocessing import (
    build_logistic_pipeline,
    build_random_forest_pipeline,
    build_xgboost_pipeline,
    clean_features,
)


def _predict_proba(pipeline, X: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(X)[:, 1]


def _metrics_row(name: str, split: str, metrics: dict) -> dict:
    return {
        "model": name,
        "split": split,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "threshold": metrics["threshold"],
    }


def _pick_examples(X: pd.DataFrame, y: pd.Series, proba: np.ndarray) -> dict:
    """Real test-set rows the dashboard can load (not fake companies)."""
    frame = X.copy()
    frame["bankrupt"] = y.to_numpy()
    frame["probability"] = proba

    healthy = frame[frame["bankrupt"] == 0].sort_values("probability")
    distressed = frame[frame["bankrupt"] == 1].sort_values("probability", ascending=False)

    def pack(row, label):
        values = {name: float(row[name]) if pd.notna(row[name]) else None for name in FEATURE_NAMES}
        return {
            "label": label,
            "true_bankrupt": int(row["bankrupt"]),
            "model_probability": float(row["probability"]),
            "values": values,
        }

    samples = {}
    if len(healthy):
        samples["low_risk_example"] = pack(healthy.iloc[0], "Known healthy company (true label = 0)")
    if len(distressed):
        samples["high_risk_example"] = pack(distressed.iloc[0], "Known bankrupt company (true label = 1)")
    return samples


def train() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading UCI Polish Companies Bankruptcy dataset (3-year case)...")
    df = load_dataset()
    summary = dataset_summary(df)
    print(
        f"  rows={summary['n_rows']}  features={summary['n_features']}  "
        f"bankrupt={summary['n_bankrupt']} ({summary['bankrupt_rate']:.1%})  "
        f"missing_cells={summary['missing_cells']}"
    )

    X, y = split_xy(df)
    X = clean_features(X)

    # --- Leakage-safe splits: test is locked until the very end ---
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VAL_SIZE,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )

    n_neg = int((y_fit == 0).sum())
    n_pos = int((y_fit == 1).sum())
    print(f"  fit={len(X_fit)}  val={len(X_val)}  test={len(X_test)}")
    print(f"  class imbalance on fit set: healthy={n_neg}  bankrupt={n_pos}")

    builders = {
        "logistic_regression": build_logistic_pipeline,
        "random_forest": build_random_forest_pipeline,
        "xgboost": build_xgboost_pipeline,
    }

    fitted = {}
    val_scores = {}
    comparison_rows = []

    for name, builder in builders.items():
        print(f"\nTraining {name}...")
        pipeline = builder(n_neg, n_pos)
        pipeline.fit(X_fit, y_fit)
        fitted[name] = pipeline

        val_proba = _predict_proba(pipeline, X_val)
        val_metrics = compute_metrics(y_val, val_proba, threshold=0.5)
        val_scores[name] = val_metrics
        comparison_rows.append(_metrics_row(name, "validation", val_metrics))
        print(
            f"  val  acc={val_metrics['accuracy']:.3f}  rec={val_metrics['recall']:.3f}  "
            f"f1={val_metrics['f1']:.3f}  roc_auc={val_metrics['roc_auc']:.3f}  "
            f"pr_auc={val_metrics['pr_auc']:.3f}"
        )

    # Select by validation PR-AUC (threshold-free, minority-class aware).
    winner = max(val_scores, key=lambda key: val_scores[key]["pr_auc"])
    print(f"\nSelected model by validation PR-AUC: {winner}")

    winner_val_proba = _predict_proba(fitted[winner], X_val)
    threshold, val_f1 = tune_threshold(y_val, winner_val_proba)
    print(f"  tuned decision threshold on validation F1: t={threshold:.2f} (F1={val_f1:.3f})")

    # Retrain the winner on the FULL training set (fit + val), still hiding test.
    n_neg_full = int((y_train_full == 0).sum())
    n_pos_full = int((y_train_full == 1).sum())
    final_pipeline = builders[winner](n_neg_full, n_pos_full)
    print(f"Retraining {winner} on the full training set ({len(X_train_full)} rows)...")
    final_pipeline.fit(X_train_full, y_train_full)

    test_proba = _predict_proba(final_pipeline, X_test)
    test_metrics = compute_metrics(y_test, test_proba, threshold=threshold)
    print(
        f"  TEST acc={test_metrics['accuracy']:.3f}  prec={test_metrics['precision']:.3f}  "
        f"rec={test_metrics['recall']:.3f}  f1={test_metrics['f1']:.3f}  "
        f"roc_auc={test_metrics['roc_auc']:.3f}  pr_auc={test_metrics['pr_auc']:.3f}"
    )
    comparison_rows.append(_metrics_row(winner, "test", test_metrics))
    save_comparison_table(comparison_rows, COMPARISON_PATH)

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        PLOTS_DIR / "confusion_matrix.png",
        f"Confusion matrix — {winner} (test)",
    )
    plot_roc(y_test, test_proba, PLOTS_DIR / "roc_curve.png", f"ROC curve — {winner} (test)")
    plot_pr(y_test, test_proba, PLOTS_DIR / "pr_curve.png", f"Precision-recall — {winner} (test)")

    # SHAP: background from training data only.
    rng = np.random.RandomState(RANDOM_STATE)
    bg_size = min(SHAP_BACKGROUND_SIZE, len(X_train_full))
    global_size = min(SHAP_GLOBAL_SAMPLE_SIZE, len(X_train_full))
    bg_idx = rng.choice(len(X_train_full), size=bg_size, replace=False)
    global_idx = rng.choice(len(X_train_full), size=global_size, replace=False)
    X_background = X_train_full.iloc[bg_idx]
    X_global = X_train_full.iloc[global_idx]

    print("Computing SHAP explanations (training sample only)...")
    explainer = make_explainer(final_pipeline, X_background)
    shap_matrix = shap_values_for(final_pipeline, explainer, X_global)
    importance = global_importance(shap_matrix, FEATURE_NAMES)
    save_json({"model": winner, "features": importance}, SHAP_GLOBAL_PATH)
    plot_feature_importance(
        importance,
        PLOTS_DIR / "feature_importance.png",
        f"Global SHAP importance — {winner}",
    )

    train_medians = X_train_full.median(numeric_only=True)
    joblib.dump(final_pipeline, PIPELINE_PATH)
    joblib.dump(X_background, BACKGROUND_PATH)
    joblib.dump(train_medians, TRAIN_MEDIANS_PATH)

    samples = _pick_examples(X_test, y_test, test_proba)
    # Attach a local explanation to each sample so the UI has a fallback.
    for sample in samples.values():
        row = pd.DataFrame([sample["values"]], columns=FEATURE_NAMES)
        row = clean_features(row)
        local_shap = shap_values_for(final_pipeline, explainer, row)[0]
        sample["top_factors"] = local_factors(
            local_shap, row.iloc[0], train_medians, top_k=TOP_SHAP_FEATURES
        )

    with SAMPLES_PATH.open("w", encoding="utf-8") as handle:
        json.dump(samples, handle, indent=2)

    metadata = {
        "model_name": winner,
        "threshold": threshold,
        "feature_names": FEATURE_NAMES,
        "random_state": RANDOM_STATE,
        "imbalance_strategy": (
            "class_weight='balanced' for LR/RF; "
            "scale_pos_weight=n_neg/n_pos for XGBoost; "
            "F1-maximising threshold tuned on validation only"
        ),
        "selection_rule": "highest validation PR-AUC",
        "dataset": {
            "name": "UCI Polish Companies Bankruptcy Data",
            "id": 365,
            "forecast_year": 3,
            **summary,
        },
        "split_sizes": {
            "fit": int(len(X_fit)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }
    joblib.dump(metadata, METADATA_PATH)

    payload = {
        "metadata": metadata,
        "validation": {name: val_scores[name] for name in val_scores},
        "test": {winner: test_metrics},
        "selected_model": winner,
        "threshold": threshold,
        "top_features": importance[:15],
    }
    save_json(payload, METRICS_PATH)

    print(f"\nSaved pipeline → {PIPELINE_PATH}")
    print(f"Saved metrics  → {METRICS_PATH}")
    print("Training complete.")
    return payload


if __name__ == "__main__":
    train()
