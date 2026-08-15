"""
Financial-ratio feature dictionary.

Why this file exists:
  The UCI dataset names columns X1..X64. Interviews and the UI need
  the actual formulas and a one-line plain-English meaning.

Inputs: a feature name such as "X2".
Outputs: formula, plain explanation, and group (profitability, leverage, ...).
"""

# Official UCI attribute descriptions (Ziemba, Tomczak, Tomczak 2016).
FEATURE_INFO = {
    "X1": {"formula": "net profit / total assets", "plain": "Return on assets: profit earned from the company's assets.", "group": "Profitability"},
    "X2": {"formula": "total liabilities / total assets", "plain": "Leverage: how much of the assets are financed by debt.", "group": "Leverage"},
    "X3": {"formula": "working capital / total assets", "plain": "Share of assets that is short-term operating liquidity.", "group": "Liquidity"},
    "X4": {"formula": "current assets / short-term liabilities", "plain": "Current ratio: can short-term debts be covered by current assets?", "group": "Liquidity"},
    "X5": {"formula": "[(cash + short-term securities + receivables - short-term liabilities) / (operating expenses - depreciation)] * 365", "plain": "Cash-position days: how long the liquid surplus could fund operations.", "group": "Liquidity"},
    "X6": {"formula": "retained earnings / total assets", "plain": "Accumulated profits kept in the business, relative to assets.", "group": "Profitability"},
    "X7": {"formula": "EBIT / total assets", "plain": "Operating profitability before interest and tax.", "group": "Profitability"},
    "X8": {"formula": "book value of equity / total liabilities", "plain": "Equity cushion relative to total debt.", "group": "Leverage"},
    "X9": {"formula": "sales / total assets", "plain": "Asset turnover: how much sales each unit of assets generates.", "group": "Efficiency"},
    "X10": {"formula": "equity / total assets", "plain": "Solvency: fraction of assets owned by shareholders, not creditors.", "group": "Leverage"},
    "X11": {"formula": "(gross profit + extraordinary items + financial expenses) / total assets", "plain": "Broad profitability relative to assets.", "group": "Profitability"},
    "X12": {"formula": "gross profit / short-term liabilities", "plain": "Gross profit available to cover short-term debts.", "group": "Profitability"},
    "X13": {"formula": "(gross profit + depreciation) / sales", "plain": "Cash-like profit margin on sales.", "group": "Profitability"},
    "X14": {"formula": "(gross profit + interest) / total assets", "plain": "Profit plus interest, relative to assets.", "group": "Profitability"},
    "X15": {"formula": "(total liabilities * 365) / (gross profit + depreciation)", "plain": "Days of cash profit needed to repay all liabilities.", "group": "Leverage"},
    "X16": {"formula": "(gross profit + depreciation) / total liabilities", "plain": "Cash-like profit covering total debt.", "group": "Leverage"},
    "X17": {"formula": "total assets / total liabilities", "plain": "Inverse leverage: assets available per unit of debt.", "group": "Leverage"},
    "X18": {"formula": "gross profit / total assets", "plain": "Gross profitability of the asset base.", "group": "Profitability"},
    "X19": {"formula": "gross profit / sales", "plain": "Gross profit margin.", "group": "Profitability"},
    "X20": {"formula": "(inventory * 365) / sales", "plain": "Inventory days: how long stock sits before being sold.", "group": "Efficiency"},
    "X21": {"formula": "sales (n) / sales (n-1)", "plain": "Sales growth versus the previous year.", "group": "Efficiency"},
    "X22": {"formula": "profit on operating activities / total assets", "plain": "Operating return on assets.", "group": "Profitability"},
    "X23": {"formula": "net profit / sales", "plain": "Net profit margin.", "group": "Profitability"},
    "X24": {"formula": "gross profit (in 3 years) / total assets", "plain": "Three-year gross profit relative to assets.", "group": "Profitability"},
    "X25": {"formula": "(equity - share capital) / total assets", "plain": "Reserves and retained equity relative to assets.", "group": "Leverage"},
    "X26": {"formula": "(net profit + depreciation) / total liabilities", "plain": "Cash-like earnings covering total debt.", "group": "Leverage"},
    "X27": {"formula": "profit on operating activities / financial expenses", "plain": "Interest coverage from operating profit.", "group": "Leverage"},
    "X28": {"formula": "working capital / fixed assets", "plain": "Working capital relative to long-term assets.", "group": "Liquidity"},
    "X29": {"formula": "logarithm of total assets", "plain": "Company size (log of total assets).", "group": "Size"},
    "X30": {"formula": "(total liabilities - cash) / sales", "plain": "Net debt load relative to sales.", "group": "Leverage"},
    "X31": {"formula": "(gross profit + interest) / sales", "plain": "Gross profit plus interest, as a share of sales.", "group": "Profitability"},
    "X32": {"formula": "(current liabilities * 365) / cost of products sold", "plain": "Days of COGS represented by current liabilities.", "group": "Efficiency"},
    "X33": {"formula": "operating expenses / short-term liabilities", "plain": "Operating cost load versus short-term debt.", "group": "Efficiency"},
    "X34": {"formula": "operating expenses / total liabilities", "plain": "Operating cost load versus total debt.", "group": "Efficiency"},
    "X35": {"formula": "profit on sales / total assets", "plain": "Sales profit relative to assets.", "group": "Profitability"},
    "X36": {"formula": "total sales / total assets", "plain": "Sales generated per unit of assets.", "group": "Efficiency"},
    "X37": {"formula": "(current assets - inventories) / long-term liabilities", "plain": "Quick assets covering long-term debt. Often missing when long-term debt is 0.", "group": "Liquidity"},
    "X38": {"formula": "constant capital / total assets", "plain": "Long-term capital (equity + long-term debt) as a share of assets.", "group": "Leverage"},
    "X39": {"formula": "profit on sales / sales", "plain": "Sales profit margin.", "group": "Profitability"},
    "X40": {"formula": "(current assets - inventory - receivables) / short-term liabilities", "plain": "Cash ratio: very liquid assets versus short-term debt.", "group": "Liquidity"},
    "X41": {"formula": "total liabilities / ((profit on operating activities + depreciation) * (12/365))", "plain": "Liabilities relative to annualised operating cash profit.", "group": "Leverage"},
    "X42": {"formula": "profit on operating activities / sales", "plain": "Operating profit margin.", "group": "Profitability"},
    "X43": {"formula": "rotation receivables + inventory turnover in days", "plain": "Operating cycle length in days.", "group": "Efficiency"},
    "X44": {"formula": "(receivables * 365) / sales", "plain": "Receivable days: how long customers take to pay.", "group": "Efficiency"},
    "X45": {"formula": "net profit / inventory", "plain": "Profit generated per unit of inventory.", "group": "Efficiency"},
    "X46": {"formula": "(current assets - inventory) / short-term liabilities", "plain": "Quick ratio: current assets excluding stock, versus short-term debt.", "group": "Liquidity"},
    "X47": {"formula": "(inventory * 365) / cost of products sold", "plain": "Inventory days based on cost of goods sold.", "group": "Efficiency"},
    "X48": {"formula": "EBITDA / total assets", "plain": "EBITDA return on assets.", "group": "Profitability"},
    "X49": {"formula": "EBITDA / sales", "plain": "EBITDA margin.", "group": "Profitability"},
    "X50": {"formula": "current assets / total liabilities", "plain": "Current assets covering all liabilities.", "group": "Liquidity"},
    "X51": {"formula": "short-term liabilities / total assets", "plain": "Short-term debt as a share of assets.", "group": "Leverage"},
    "X52": {"formula": "(short-term liabilities * 365) / cost of products sold", "plain": "Days of COGS represented by short-term debt.", "group": "Efficiency"},
    "X53": {"formula": "equity / fixed assets", "plain": "Equity financing of long-term assets.", "group": "Leverage"},
    "X54": {"formula": "constant capital / fixed assets", "plain": "Long-term capital covering fixed assets.", "group": "Leverage"},
    "X55": {"formula": "working capital", "plain": "Current assets minus current liabilities (not a ratio; a level).", "group": "Liquidity"},
    "X56": {"formula": "(sales - cost of products sold) / sales", "plain": "Gross margin on sales.", "group": "Profitability"},
    "X57": {"formula": "(current assets - inventory - short-term liabilities) / (sales - gross profit - depreciation)", "plain": "A liquidity / cost coverage mix ratio.", "group": "Liquidity"},
    "X58": {"formula": "total costs / total sales", "plain": "Cost ratio: how much of sales is consumed by costs.", "group": "Profitability"},
    "X59": {"formula": "long-term liabilities / equity", "plain": "Long-term debt relative to shareholders' equity.", "group": "Leverage"},
    "X60": {"formula": "sales / inventory", "plain": "Inventory turnover.", "group": "Efficiency"},
    "X61": {"formula": "sales / receivables", "plain": "Receivables turnover.", "group": "Efficiency"},
    "X62": {"formula": "(short-term liabilities * 365) / sales", "plain": "Short-term liability days versus sales.", "group": "Efficiency"},
    "X63": {"formula": "sales / short-term liabilities", "plain": "Sales covering short-term debt.", "group": "Efficiency"},
    "X64": {"formula": "sales / fixed assets", "plain": "Fixed-asset turnover.", "group": "Efficiency"},
}

FEATURE_NAMES = [f"X{i}" for i in range(1, 65)]


def describe_feature(name: str) -> dict:
    """Return formula/plain text for one feature. Input: 'X2'. Output: dict."""
    return FEATURE_INFO.get(name, {"formula": name, "plain": name, "group": "Other"})


def feature_groups() -> dict:
    """Group feature names for the dashboard form. Output: {group: [X1, ...]}."""
    groups = {}
    for name, info in FEATURE_INFO.items():
        groups.setdefault(info["group"], []).append(name)
    return groups
