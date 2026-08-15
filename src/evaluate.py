"""
Evaluation metrics and plots.

Why this file exists:
  Accuracy is misleading when ~95% of companies are not bankrupt.
  This module computes the metrics we actually care about and saves
  the comparison table, ROC, PR curve, and confusion matrix.

Input: true labels y and predicted probabilities.
Output: metric dicts, CSV/JSON files, and PNG plots.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import PLOTS_DIR, RESULTS_DIR


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """
    Compute classification metrics for the bankrupt class (pos_label=1).

    PR-AUC (average_precision) is especially useful here: it focuses on
    the rare positive class, unlike ROC-AUC which can look optimistic
    when negatives dominate.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }
    return metrics


def tune_threshold(y_true, y_proba) -> tuple[float, float]:
    """
    Pick a probability cutoff on VALIDATION data that maximises F1.

    We do not tune this on the test set. Default search is 0.10..0.90.
    Returns (best_threshold, best_f1).
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.10, 0.90, 81):
        score = f1_score(y_true, (y_proba >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(threshold)
    return best_t, best_f1


def save_comparison_table(rows: list[dict], path: Path) -> pd.DataFrame:
    """Write the model-comparison CSV used by the dashboard and README."""
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def plot_confusion_matrix(cm: list[list[int]], path: Path, title: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["Pred healthy (0)", "Pred bankrupt (1)"],
        yticklabels=["True healthy (0)", "True bankrupt (1)"],
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roc(y_true, y_proba, path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC-AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#94a3b8", ls="--", label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_pr(y_true, y_proba, path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    baseline = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#7c3aed", lw=2, label=f"PR-AUC = {pr_auc:.3f}")
    ax.hlines(baseline, 0, 1, colors="#94a3b8", linestyles="--", label=f"Baseline = {baseline:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_feature_importance(items: list[dict], path: Path, title: str) -> None:
    """Horizontal bar chart of mean |SHAP| values."""
    frame = pd.DataFrame(items).sort_values("mean_abs_shap", ascending=True).tail(15)
    labels = frame["feature"] + "  " + frame["formula"].str.slice(0, 42)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(labels, frame["mean_abs_shap"], color="#0f766e")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
