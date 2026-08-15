# Interview Guide

Use this file to practise explaining the project. Each item has a **short answer** (say this first) and a **deeper explanation** (if the interviewer asks “how?” or “why?”).

The story you should be able to tell in under a minute:

> I wanted to predict financial distress using financial ratios. I used a real bankruptcy dataset from UCI. I first built Logistic Regression as a baseline, then compared it with Random Forest and XGBoost. Because the dataset was imbalanced, I focused on precision, recall, F1, ROC-AUC and PR-AUC instead of relying on accuracy. I selected the best model based on validation performance. Finally, I used SHAP to explain which financial ratios were driving each prediction, and I exposed the trained model through FastAPI with a simple dashboard.

---

## 1. What is your project?

**Short:** An explainable system that estimates whether a company is at high risk of bankruptcy from its financial ratios, and shows *why*.

**Deeper:** It is a binary classifier trained on the UCI Polish Companies Bankruptcy dataset (3-year case). Logistic Regression, Random Forest and XGBoost are compared. The selected model is served by FastAPI. SHAP explains global feature importance and each individual prediction. The UI is a small HTML dashboard, not a complex product.

---

## 2. What problem are you solving?

**Short:** Banks, auditors and analysts want an early warning that a firm may fail, using numbers already in the financial statements.

**Deeper:** Bankruptcy is costly. Ratio-based models (Altman Z-score and later ML models) try to flag weak solvency, liquidity or profitability before default. This project is a modern, explainable version of that idea — a *risk score*, not a legal or accounting verdict.

---

## 3. Why did you choose this problem?

**Short:** It is a real tabular ML problem with messy data, imbalance, and a clear need for explainability — all things interviewers care about.

**Deeper:** I can talk about leakage, class imbalance, metric choice, model comparison, and SHAP without adding unnecessary tools (no LLMs, no deep learning on 64 ratios). The dataset is public and reproducible.

---

## 4. What dataset did you use?

**Short:** The Polish Companies Bankruptcy Data from the UCI Machine Learning Repository (ID 365), 3-year forecasting case.

**Deeper:** Source: https://archive.ics.uci.edu/dataset/365/polish-companies-bankruptcy-data  
DOI: https://doi.org/10.24432/C5F600  
Collected from EMIS; bankrupt firms 2000–2012, operating firms 2007–2013. Loaded with `ucimlrepo` (CSV/ZIP fallback) in `src/data_loader.py`.

---

## 5. What does each row represent?

**Short:** One company’s financial statement, compressed into 64 ratios, from year 3 of the forecast window.

**Deeper:** The same company is not used as a time series here. Each row is a cross-section. The label is whether bankruptcy occurred within the next 3 years.

---

## 6. What is the target variable?

**Short:** `bankrupt`: 0 = did not fail within 3 years, 1 = did fail.

**Deeper:** About 495 positives vs 10,008 negatives in the official 3-year file (~4.7% positive). The model outputs P(class = 1), which we phrase as predicted bankruptcy risk.

---

## 7. Is this classification or regression?

**Short:** Classification.

**Deeper:** The label is a category (bankrupt / not), not a continuous amount such as “days until default” or “loss given default”. We do output a probability, but the *task* is still binary classification.

---

## 8. Why is it classification?

**Short:** Because the ground-truth outcome is a yes/no event: bankruptcy within the horizon.

**Deeper:** If I had a survival time I might use survival analysis. If I had a credit score to predict I might use regression. Here UCI gives a binary class, so classification is the honest match.

---

## 9. What preprocessing did you perform?

**Short:** Numeric conversion, infinities → NaN, median imputation (fit on train only), scaling only for logistic regression.

**Deeper:**
- `clean_features` does not learn statistics, so it can run on all data.
- `SimpleImputer(strategy="median")` is inside each sklearn `Pipeline` and is **fit on training data only**.
- Trees are not scaled; logistic regression is, because coefficients live in a linear space.
- Rows are not dropped just because a ratio is missing (X37 is often missing).

---

## 10. How did you handle missing values?

**Short:** Median imputation inside the pipeline, fitted on train, applied to val/test/API inputs.

**Deeper:** Median is robust to extreme financial outliers. Mean would be pulled by a few huge ratios. Deleting rows would throw away many valid firms. XGBoost can natively handle NaN, but I still imputed so all three models share one missing-value policy and the API behaves the same way.

---

## 11. How did you handle class imbalance?

**Short:** Class weights for LR and RF; `scale_pos_weight = n_neg / n_pos` for XGBoost; F1-based threshold tuned on validation. No SMOTE.

**Deeper:** SMOTE invents synthetic ratio vectors that may not be accounting-consistent (e.g. X2 and X10 are linked). Weights keep the real data and just punish mistakes on the rare class more. Threshold tuning is a separate operating-point choice; model *selection* uses PR-AUC, which does not need a threshold.

---

## 12. Why isn't accuracy enough?

**Short:** A dummy model that always says “healthy” is already ~95% accurate and never finds a bankrupt firm.

**Deeper:** Accuracy is dominated by the majority class. For distress prediction, missing a future bankrupt (false negative) is usually worse than extra review of a healthy firm (false positive). So we track recall, precision, F1, ROC-AUC and PR-AUC.

---

## 13. What is precision?

**Short:** Of the companies I flagged as high risk, what fraction actually went bankrupt?

**Deeper:** Precision = TP / (TP + FP). Low precision means lots of false alarms. That wastes analyst time.

---

## 14. What is recall?

**Short:** Of the companies that truly went bankrupt, what fraction did I catch?

**Deeper:** Recall = TP / (TP + FN). Low recall means the warning system is missing the cases you built it for. In this domain recall is often the first number I look at after PR-AUC.

---

## 15. What is F1?

**Short:** The harmonic mean of precision and recall — one number when both matter.

**Deeper:** F1 = 2PR / (P + R). It is low if either precision or recall is low. I maximise F1 on validation to pick a probability cutoff. I do **not** pick that cutoff on the test set.

---

## 16. What is ROC-AUC?

**Short:** How well the model ranks bankrupt companies above healthy ones, across all thresholds.

**Deeper:** ROC plots true-positive rate vs false-positive rate. AUC = 1 is perfect, 0.5 is random. ROC can look strong on imbalanced data because true negatives are easy. Still useful, but not sufficient alone.

---

## 17. What is PR-AUC?

**Short:** Area under the precision-recall curve — the imbalance-aware ranking metric.

**Deeper:** Average precision summarises precision at every recall level. The no-skill baseline is the positive rate (~0.047), not 0.5. I used validation PR-AUC as the **model selection** rule because it focuses on the rare bankrupt class.

---

## 18. Why did you use Logistic Regression?

**Short:** A simple, linear, explainable baseline. If trees cannot beat it by much, I should not overclaim.

**Deeper:** It models log-odds as a weighted sum of (scaled) ratios. `class_weight="balanced"` is easy to justify. Coefficients are signed, but I still use SHAP on the *final* model so the explanation method is consistent.

---

## 19. Why Random Forest?

**Short:** A nonlinear baseline: many decision trees that vote, capturing interactions without boosting.

**Deeper:** Each tree is trained on a bootstrap sample; splits use random feature subsets. Depth and `min_samples_leaf` are capped to reduce overfitting. It is a sanity check between a linear model and XGBoost.

---

## 20. Why XGBoost?

**Short:** A strong default for tabular data: shallow trees added sequentially to correct previous errors.

**Deeper:** Gradient boosting minimises a loss by fitting new trees to residuals (more precisely, to gradients). Regularisation comes from `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`. `scale_pos_weight` handles imbalance. I still **selected** the winner by validation PR-AUC — XGBoost is the main candidate, not an automatic champion.

---

## 21. What is overfitting?

**Short:** Memorising the training set so performance looks great in-sample but drops on new companies.

**Deeper:** Deep trees and too many boosting rounds overfit noise and rare-class quirks. I limited depth, used subsampling, compared models on a **validation** split, and reported **test** metrics only once.

---

## 22. How did you prevent data leakage?

**Short:** Split first. Fit imputers, scalers, threshold, and model choice on training/validation only. Touch the test set once.

**Deeper:** Leakage examples I avoided:
- imputing with the full-dataset median
- scaling with test-set mean/std
- using test metrics to pick XGBoost vs RF
- tuning the probability threshold on test
- computing SHAP “importance” on the test labels

sklearn `Pipeline` makes the first two hard to get wrong if you only `fit` on train.

---

## 23. What is SHAP?

**Short:** A method that attributes a prediction to features, based on Shapley values from game theory.

**Deeper:** Each feature gets a credit equal to its average contribution across all coalitions of other features. For trees, `TreeExplainer` computes this efficiently. The sum of SHAP values plus a base value reconstructs the model output (log-odds or probability, depending on the explainer).

---

## 24. How does SHAP explain a prediction?

**Short:** For one company, each ratio gets a signed impact. Positive impact raises predicted bankruptcy risk; negative impact is protective.

**Deeper:** I take the SHAP vector for class 1, sort by absolute value, and show the top factors. “High” / “Low” is relative to the **training median** of that ratio, not a hard-coded accounting rule. Global importance is mean |SHAP| over a training sample.

---

## 25. What were your biggest challenges?

**Short:** Missing ratios, ~5% positives, and explaining a 64-dimensional model without pretending accuracy is the goal.

**Deeper:** X37 is often missing. Infinite ratios appear when denominators are zero. A 0.5 threshold may not maximise F1. SHAP must run on the *transformed* features (after imputation, and after scaling for LR). The API has to apply the **same** pipeline as training.

---

## 26. What are the limitations?

**Short:** Historical Polish firms, ratios only, probabilistic not causal, not financial advice, may not transfer to today’s companies.

**Deeper:** Different accounting standards, inflation, industry mix, and fraud can all break a 2000–2013 Polish model. There is no text from annual reports, no market prices, and no time-series of the same firm. Correlation of a SHAP feature with risk is not a proof that “changing X2 would save the company”.

---

## 27. How would you improve the project?

**Short:** Newer data, probability calibration, maybe annual-report text or macro features — only if they are justified.

**Deeper (optional, not implemented):**
- Isotonic / Platt calibration of probabilities
- Cost-sensitive thresholds (FN more expensive than FP)
- External validation on another country
- Survival models if time-to-default is available
- NLP on filings (FinBERT etc.) as a *future* extension, not needed for this version

---

## Extra questions you should expect

**Why not LSTM / transformers?**  
64 static ratios are tabular. Sequence models need a true time sequence per company, which this UCI table does not provide.

**Why not SMOTE?**  
It fabricates companies. Weights and `scale_pos_weight` keep real statements.

**What is `scale_pos_weight`?**  
Roughly `count(healthy) / count(bankrupt)` so the positive class’s gradient is up-weighted in XGBoost.

**Train / val / test sizes?**  
80% train, 20% test, both stratified. The train set is split again 80/20 into fit and validation. Winner is refit on all of train, then tested once.

**Why median not mean?**  
Financial ratios have heavy tails and outliers; the median is a more stable “typical” value.
