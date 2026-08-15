"""
Project-wide settings.

Why this file exists:
  Training, evaluation, SHAP, and the API must share the same paths,
  random seed, and split ratios. Putting them here keeps results reproducible.

Inputs: none (constants only).
Outputs: paths and experiment settings imported by other modules.
"""

from pathlib import Path

# Fixed seed so train/test splits and model fitting can be reproduced.
RANDOM_STATE = 42

# Held-out test fraction. Stratified because bankruptcy is rare.
TEST_SIZE = 0.20

# Validation fraction taken from the training set only (never from test).
# Used for model comparison and optional threshold tuning.
VAL_SIZE = 0.20

# UCI Machine Learning Repository dataset id for Polish companies bankruptcy.
UCI_DATASET_ID = 365

# 3rd-year case: financial ratios from year 3, label = bankrupt within 3 years.
FORECAST_YEAR = 3

# How many top SHAP features to return for one prediction.
TOP_SHAP_FEATURES = 8

# Sample size for global SHAP (full 8k+ rows is slow and unnecessary).
SHAP_BACKGROUND_SIZE = 200
SHAP_GLOBAL_SAMPLE_SIZE = 400

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

CACHE_CSV = DATA_DIR / "polish_3year.csv"
PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.joblib"
BACKGROUND_PATH = MODELS_DIR / "shap_background.joblib"
TRAIN_MEDIANS_PATH = MODELS_DIR / "train_medians.joblib"

METRICS_PATH = RESULTS_DIR / "metrics.json"
COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
SHAP_GLOBAL_PATH = RESULTS_DIR / "shap_global.json"
SAMPLES_PATH = RESULTS_DIR / "sample_companies.json"
