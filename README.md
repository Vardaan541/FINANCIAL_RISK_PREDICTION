# Explainable Financial Distress Prediction System

A college-level machine learning project that estimates **whether a company is at risk of bankruptcy** from its financial ratios, then **explains the prediction** with SHAP.

This is **predicted bankruptcy risk**, not a guarantee and not financial advice.

---

## Project Overview

Banks and analysts often ask a simple question:

> Given this year’s financial ratios, how likely is this company to go bankrupt in the next few years — and *why*?

This project answers that with a real public dataset and three models:

1. **Logistic Regression** — linear baseline  
2. **Random Forest** — nonlinear tree baseline  
3. **XGBoost** — strong tabular model (selected by validation PR-AUC in this run)

The trained model is served by a small **FastAPI** app and a **plain HTML dashboard** (no React/Next.js build step). The dashboard asks for everyday accounts — assets, debts, sales, profit — and converts them into ratios behind the scenes. You do not type X1–X64.

---

## Why this problem?

- Bankruptcy is rare but expensive, so an early warning is useful.
- The inputs (financial ratios) are the same numbers students already see in accounting.
- The data is **imbalanced**, so you cannot hide behind accuracy — a good interview topic.
- Finance users will not trust a black box, so **SHAP explainability** is part of the product, not an add-on.

---

## Dataset

**Polish Companies Bankruptcy Data**, UCI Machine Learning Repository, ID 365.

- Official page: https://archive.ics.uci.edu/dataset/365/polish-companies-bankruptcy-data
- DOI: https://doi.org/10.24432/C5F600
- This project uses the **3-year forecasting case**: ratios from year 3, label = bankrupt within 3 years.
- Loaded size in this repo: **10,503** companies, **64** ratios, **495** bankrupt (4.7%).

Each row is one company’s financial statement summarised as ratios. Details and citation: [`data/README.md`](data/README.md).

The loader uses `ucimlrepo` first, then falls back to the official UCI CSV/ZIP. After the first download it caches `data/polish_3year.csv`.

---

## Features

The model sees **X1–X64**. A few that are easy to explain in an interview:

| Code | Formula | Plain English |
| --- | --- | --- |
| X2 | total liabilities / total assets | How much of the company’s assets are financed by liabilities. |
| X10 | equity / total assets | How much of the assets belong to shareholders, not creditors. |
| X1 | net profit / total assets | Profitability of the asset base (ROA). |
| X3 | working capital / total assets | Short-term liquidity relative to size. |
| X4 | current assets / short-term liabilities | Current ratio: can near-term debts be covered? |
| X27 | operating profit / financial expenses | Interest coverage from operations. |

Full formulas: [`src/features.py`](src/features.py).  
**Which ratios actually matter** is computed from the trained model with SHAP — do not memorise a guessed ranking.

---

## Machine Learning Approach

```
Dataset
  → inspect & clean (inf → NaN, types)
  → stratified 80/20 train/test
  → validation split from train only
  → Logistic Regression (baseline)
  → Random Forest (nonlinear baseline)
  → XGBoost (final candidate)
  → pick winner by validation PR-AUC
  → tune decision threshold on validation F1
  → refit winner on full train
  → evaluate once on test
  → SHAP (global + local)
  → FastAPI + dashboard
```

**Logistic Regression** — a weighted sum of (scaled) ratios. If this is already decent, trees should beat it for a good reason.

**Random Forest** — many shallow-ish trees that vote. Captures interactions without boosting.

**XGBoost** — trees added sequentially to correct previous errors. Usually strong on tabular data. We still **select** it only if validation PR-AUC is best (it was, in this run).

**SHAP** — assigns each ratio a credit for pushing a prediction toward or away from bankruptcy.

---

## Data Preprocessing

Decisions (all documented in `src/preprocessing.py`):

| Issue | What we do | Why |
| --- | --- | --- |
| Missing ratios | Median imputation in a sklearn `Pipeline` | Do not drop most of the table. X37 is often missing on purpose. |
| `inf` / `-inf` | Convert to NaN, then impute | Divide-by-zero in a ratio is “unknown”, not a huge number. |
| Outliers (LR only) | Clip to train 1st–99th percentiles | Extreme ratios can break a linear model. Trees do not need this. |
| Different scales (LR only) | `StandardScaler` | Logistic regression cares about magnitude. Trees do not. |
| Class imbalance | `class_weight="balanced"` (LR/RF); `scale_pos_weight = n_neg/n_pos` (XGBoost) | No SMOTE — synthetic ratios may not be accounting-consistent. |
| Leakage | Split first; fit imputer/scaler/clipper/threshold on train/val only | Test is used **once**, after the model is chosen. |

---

## Evaluation

Accuracy is reported but it is **not** the headline metric. A dummy “always healthy” rule is already ~95% accurate.

| Metric | Meaning here |
| --- | --- |
| **Precision** | Of companies flagged high-risk, how many truly went bankrupt? |
| **Recall** | Of companies that went bankrupt, how many did we catch? |
| **F1** | Balance of precision and recall; used to pick a probability cutoff. |
| **ROC-AUC** | Ranking quality across thresholds (can look optimistic when negatives dominate). |
| **PR-AUC** | Ranking quality on the rare bankrupt class. Used to **select** the model. Baseline PR-AUC ≈ 0.047 (the positive rate). |

---

## Results

These numbers come from `python -m src.train` on the real UCI 3-year file (`random_state=42`). They are also stored in [`results/metrics.json`](results/metrics.json).

**Splits:** fit 6,721 · validation 1,681 · test 2,101 (stratified).

### Validation (used for model selection)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.736 | 0.090 | 0.506 | 0.153 | 0.705 | 0.126 |
| Random Forest | 0.918 | 0.219 | 0.291 | 0.250 | 0.812 | 0.305 |
| **XGBoost** | **0.954** | **0.505** | **0.595** | **0.547** | **0.891** | **0.584** |

XGBoost won on validation **PR-AUC (0.584)** vs 0.305 (RF) and 0.126 (LR). That is the selection rule — not test accuracy.

A threshold of **0.63** was then chosen on validation to maximise F1 (0.580).

### Held-out test (XGBoost, one evaluation)

| Metric | Value |
| --- | ---: |
| Accuracy | 0.957 |
| Precision | 0.557 |
| Recall | 0.444 |
| F1 | 0.494 |
| ROC-AUC | 0.910 |
| PR-AUC | 0.583 |
| Confusion matrix | TN 1967, FP 35, FN 55, TP 44 (99 true bankruptcies in 2,101 companies) |

Accuracy 0.957 looks impressive; **recall 0.444** is the honest number: the model caught 44 of 99 test bankruptcies at the chosen threshold, with 35 false alarms. PR-AUC 0.583 is far above the ~0.047 no-skill baseline.

### Global SHAP (training sample)

Top ratios by mean |SHAP| in this run (not assumed in advance):

1. **X27** — operating profit / financial expenses (interest coverage)
2. **X46** — (current assets − inventory) / short-term liabilities (quick ratio)
3. **X26** — (net profit + depreciation) / total liabilities
4. **X24** — 3-year gross profit / total assets
5. **X5** — cash-position days

Plots: `results/plots/confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`, `feature_importance.png`.

---

## Architecture

```mermaid
flowchart LR
  A[UCI Polish bankruptcy data] --> B[Clean + stratified split]
  B --> C[Train LR / RF / XGBoost]
  C --> D[Select by validation PR-AUC]
  D --> E[Test once + save pipeline]
  E --> F[SHAP explainer]
  E --> G[FastAPI]
  F --> G
  G --> H[HTML dashboard]
```

One process serves both the API and the dashboard. No extra cloud services.

---

## How to Run

Python **3.9–3.11** is recommended (SHAP/XGBoost wheels). This project was trained with Python 3.9.

```bash
cd FINANCIAL_DISTRESS
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Download data, train three models, save artifacts
python -m src.train

# 2. Tests
pytest -q

# 3. API + dashboard (same process)
uvicorn backend.main:app --reload --port 8000
```

Then open:

- Prediction page: http://127.0.0.1:8000/
- Model performance: http://127.0.0.1:8000/performance
- Interactive API docs: http://127.0.0.1:8000/docs

Optional notebook (after training, or it will train again):

```bash
jupyter notebook notebooks/exploration.ipynb
```

---

## API Usage

`GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

`POST /predict` — send everyday accounts (any subset). We compute ratios, then score the saved model. Blank fields are median-imputed.

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"total_assets": 100000, "total_liabilities": 80000, "sales": 40000, "net_profit": -3000, "operating_profit": -1000, "financial_expenses": 4000}'
```

`POST /predict/ratios` still accepts X1–X64 if you already have ratios.

Example response shape:

```json
{
  "prediction": 1,
  "risk_level": "High",
  "probability": 0.78,
  "threshold": 0.63,
  "model": "xgboost",
  "n_ratios_from_your_numbers": 12,
  "note": "We turned your figures into 12 financial checks. Anything you left blank used a typical value from the training companies.",
  "top_factors": [
    {
      "feature": "X27",
      "summary": "Lower than typical: whether operating profit covers interest payments",
      "plain": "Interest coverage from operating profit.",
      "level": "Low",
      "impact": 0.21,
      "direction": "increases_risk"
    }
  ]
}
```

`risk_level` is **High** when probability ≥ the validation-tuned threshold, otherwise **Low**.

The dashboard buttons **Load low-risk example** / **Load high-risk example** fill a **real test-set company**, not fake data.

---

## Project layout

```
data/                  dataset notes + cached CSV after first download
notebooks/             educational walkthrough
src/                   load, preprocess, train, evaluate, explain, predict
models/                saved pipeline + metadata (created by training)
results/               metrics, plots, SHAP tables
backend/               FastAPI
frontend/              prediction + performance pages
tests/                 preprocessing + API tests
INTERVIEW_GUIDE.md     27 practice questions
```

---

## Limitations

- The data are **historical Polish companies** (bankruptcies ~2000–2012, operating firms ~2007–2013).
- The model is **not financial advice** and is **not a guarantee**.
- Predictions are **probabilities**, then a threshold.
- Performance on modern or non-Polish firms may be worse.
- SHAP shows **association with the model’s score**, not proof that changing a ratio would prevent bankruptcy.
- There is no industry code, news text, or macro environment in the features.

---

## Future improvements (not in this version)

- Newer / multi-country filings
- Calibrated probabilities (Platt or isotonic)
- Cost-sensitive thresholds (missed bankruptcies cost more than false alarms)
- Optional annual-report text or financial news — only if you add a real text dataset

Do not add LSTM, transformers, RAG, or Kafka for this problem. 64 static ratios are a tabular classification task.

---

## Interview story

Practise this paragraph, then use [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md) for follow-ups:

> I wanted to predict financial distress using financial ratios. I used a real bankruptcy dataset from UCI. I first built Logistic Regression as a baseline. Then I compared it with Random Forest and XGBoost. Because the dataset was imbalanced, I focused on precision, recall, F1, ROC-AUC and PR-AUC instead of relying on accuracy. I selected the best model based on validation performance. Finally, I used SHAP to explain which financial ratios were driving each prediction. I exposed the trained model through FastAPI and created a simple dashboard for predictions.
