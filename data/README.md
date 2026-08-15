# Dataset: Polish Companies Bankruptcy Data

## Name

**Polish Companies Bankruptcy Data** (UCI Machine Learning Repository, ID 365)

This project uses the **3-year forecasting case** only.

## Official source

- UCI page: https://archive.ics.uci.edu/dataset/365/polish-companies-bankruptcy-data
- DOI: https://doi.org/10.24432/C5F600
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset is downloaded programmatically by `src/data_loader.py` (via `ucimlrepo`, with a direct UCI CSV/ZIP fallback). After the first successful download it is cached as `data/polish_3year.csv` (gitignored).

Do **not** replace this with fake financial data for training.

## What each row represents

One row is **one Polish company’s financial statement** summarised as **64 financial ratios** (X1–X64), taken from the **3rd year of the forecasting period**.

The label says whether that company **went bankrupt within the following 3 years**.

The 3-year case contains **10,503** statements: **495** bankrupt and **10,008** still operating (about 4.7% bankrupt). Those counts come from the UCI documentation; the loader prints the actual loaded counts when you train.

The full UCI dump also includes 1-, 2-, 4- and 5-year cases. We keep year = 3 because:

- it is a widely used middle-horizon bankruptcy task
- it has a reasonably large sample
- “bankrupt within 3 years” is easy to explain in an interview

## What the target means

| Value | Meaning |
| --- | --- |
| `0` | The company **does not** become bankrupt within the 3-year forecasting window |
| `1` | The company **does** become bankrupt within that window |

The model output is a **predicted bankruptcy risk** (a probability), not a guarantee that a company will fail.

## Major financial features

All 64 attributes are ratios (except X29 = log of total assets, and X55 = working capital level). They are grouped below. Full formulas live in `src/features.py`.

### Profitability

How well the company earns money from sales and assets.

- **X1** net profit / total assets — return on assets
- **X7** EBIT / total assets — operating return
- **X18** gross profit / total assets
- **X23** net profit / sales — net margin

### Leverage / solvency

How much of the company is financed by debt.

- **X2** total liabilities / total assets — “how much of the assets are financed by liabilities”
- **X10** equity / total assets — shareholder cushion
- **X8** book value of equity / total liabilities
- **X51** short-term liabilities / total assets

### Liquidity

Whether short-term bills can be paid.

- **X3** working capital / total assets
- **X4** current assets / short-term liabilities (current ratio)
- **X46** (current assets − inventory) / short-term liabilities (quick ratio)

### Efficiency / activity

How fast assets, inventory and receivables turn into sales.

- **X9** sales / total assets (asset turnover)
- **X20** inventory days
- **X44** receivable days

The trained model’s **actual** important features are computed with SHAP after training. Do not assume X2 or any other ratio is “the” driver until you look at `results/shap_global.json`.

## How the data were collected (from UCI)

Financials come from the Emerging Markets Information Service (EMIS). Bankrupt firms were studied for **2000–2012**; still-operating firms for **2007–2013**.

Paper introducing the data and a boosted-tree approach:

Zięba, M., Tomczak, S. K., & Tomczak, J. M. (2016). Ensemble boosted trees with synthetic features generation in application to bankruptcy prediction. *Expert Systems with Applications*, 58, 93–101.

## Dataset limitations

- Historical Polish companies, not a live feed of modern global firms.
- Ratios only — no industry, management quality, news, or macro variables.
- Severe **class imbalance**: bankruptcy is rare, so accuracy is a weak metric.
- **Missing values** are common (especially X37, which divides by long-term liabilities).
- Some ratios can be **undefined / infinite** when a denominator is zero.
- A high-risk score is **not financial advice** and is not a causal statement.

## Citation / attribution

Tomczak, Sebastian. (2016). Polish Companies Bankruptcy Data. UCI Machine Learning Repository. https://doi.org/10.24432/C5F600

Please also cite the Expert Systems with Applications paper above if you use this dataset in a report.
