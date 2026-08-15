"""
Turn everyday financial-statement numbers into the X1–X64 ratios.

Why this file exists:
  A layperson should not have to type 64 accounting ratios. They enter
  figures from a balance sheet and profit & loss. We compute the ratios
  the trained model already expects. Anything we cannot compute is left
  blank and filled by the training-set median (same as before).

  The model is NOT retrained. Only the input form changed.

Input: a dict of statement amounts (many keys optional).
Output: a dict of X1..X64 (value or None).
"""

from __future__ import annotations

import math

from src.features import FEATURE_NAMES

# Fields shown on the dashboard. `core=True` is the short starter list.
STATEMENT_FIELDS = [
    {
        "name": "total_assets",
        "label": "Total assets",
        "hint": "Everything the company owns (cash, stock, buildings, machines).",
        "where": "Balance sheet",
        "group": "core",
    },
    {
        "name": "total_liabilities",
        "label": "Total debts",
        "hint": "Everything the company owes to banks, suppliers, and others.",
        "where": "Balance sheet",
        "group": "core",
    },
    {
        "name": "current_assets",
        "label": "Current assets",
        "hint": "Cash and things that can become cash within one year.",
        "where": "Balance sheet",
        "group": "core",
    },
    {
        "name": "short_term_liabilities",
        "label": "Short-term debts",
        "hint": "Bills and loans that must be paid within one year.",
        "where": "Balance sheet",
        "group": "core",
    },
    {
        "name": "inventory",
        "label": "Inventory / stock",
        "hint": "Unsold goods sitting in the warehouse.",
        "where": "Balance sheet",
        "group": "core",
    },
    {
        "name": "cash",
        "label": "Cash in bank",
        "hint": "Money available immediately.",
        "where": "Balance sheet",
        "group": "core",
    },
    {
        "name": "sales",
        "label": "This year's sales",
        "hint": "Total revenue / turnover for the year.",
        "where": "Profit & loss",
        "group": "core",
    },
    {
        "name": "net_profit",
        "label": "Net profit (or loss)",
        "hint": "Bottom-line profit. Use a negative number if the company made a loss.",
        "where": "Profit & loss",
        "group": "core",
    },
    {
        "name": "operating_profit",
        "label": "Operating profit",
        "hint": "Profit from running the business, before interest and tax.",
        "where": "Profit & loss",
        "group": "core",
    },
    {
        "name": "financial_expenses",
        "label": "Interest / finance costs",
        "hint": "What the company paid to borrow money.",
        "where": "Profit & loss",
        "group": "core",
    },
    {
        "name": "equity",
        "label": "Owners' funds (equity)",
        "hint": "Optional. If you leave this blank we use assets minus debts.",
        "where": "Balance sheet",
        "group": "extra",
    },
    {
        "name": "receivables",
        "label": "Money customers still owe",
        "hint": "Unpaid customer invoices (receivables).",
        "where": "Balance sheet",
        "group": "extra",
    },
    {
        "name": "fixed_assets",
        "label": "Fixed assets",
        "hint": "Buildings, land, machines — things kept for the long term.",
        "where": "Balance sheet",
        "group": "extra",
    },
    {
        "name": "long_term_liabilities",
        "label": "Long-term debts",
        "hint": "Loans that are not due this year.",
        "where": "Balance sheet",
        "group": "extra",
    },
    {
        "name": "retained_earnings",
        "label": "Retained earnings",
        "hint": "Profits kept in the business from previous years.",
        "where": "Balance sheet",
        "group": "extra",
    },
    {
        "name": "gross_profit",
        "label": "Gross profit",
        "hint": "Sales minus the cost of making or buying the goods.",
        "where": "Profit & loss",
        "group": "extra",
    },
    {
        "name": "depreciation",
        "label": "Depreciation",
        "hint": "Wear-and-tear charge on buildings and machines this year.",
        "where": "Profit & loss",
        "group": "extra",
    },
    {
        "name": "last_year_sales",
        "label": "Last year's sales",
        "hint": "Used only to see whether sales grew or shrank.",
        "where": "Profit & loss",
        "group": "extra",
    },
    {
        "name": "cost_of_products_sold",
        "label": "Cost of goods sold",
        "hint": "What it cost to produce or buy the goods that were sold.",
        "where": "Profit & loss",
        "group": "extra",
    },
    {
        "name": "operating_expenses",
        "label": "Operating expenses",
        "hint": "Day-to-day running costs (rent, salaries, utilities).",
        "where": "Profit & loss",
        "group": "extra",
    },
    {
        "name": "profit_on_sales",
        "label": "Profit from sales",
        "hint": "Optional. Profit made specifically on sales, if the report shows it.",
        "where": "Profit & loss",
        "group": "extra",
    },
]

STATEMENT_FIELD_NAMES = [item["name"] for item in STATEMENT_FIELDS]

# Short phrases for the result panel (no X1/X2 codes).
LAYMAN_LABELS = {
    "X1": "profit compared with everything the company owns",
    "X2": "how much of the company is funded by debt",
    "X3": "spare short-term money compared with company size",
    "X4": "whether short-term debts can be covered by current assets",
    "X5": "how many days cash could fund day-to-day costs",
    "X6": "saved-up profits compared with company size",
    "X7": "operating profit compared with everything the company owns",
    "X8": "owners' funds compared with total debts",
    "X9": "sales generated from the company's assets",
    "X10": "how much of the company is owned (not borrowed)",
    "X11": "broad profit compared with company size",
    "X12": "gross profit versus short-term debts",
    "X13": "cash-like profit on each sale",
    "X14": "profit plus interest compared with company size",
    "X15": "how long it would take profits to repay all debts",
    "X16": "cash-like profit versus total debts",
    "X17": "assets available for each unit of debt",
    "X18": "gross profit compared with company size",
    "X19": "gross profit on each sale",
    "X20": "how many days stock sits before it is sold",
    "X21": "whether this year's sales grew versus last year",
    "X22": "operating profit compared with company size",
    "X23": "net profit on each sale",
    "X24": "three-year profit compared with company size",
    "X25": "reserves kept in the business",
    "X26": "profit plus depreciation versus total debts",
    "X27": "whether operating profit covers interest payments",
    "X28": "spare short-term money versus buildings and machines",
    "X29": "company size",
    "X30": "debts minus cash, compared with sales",
    "X31": "gross profit plus interest on each sale",
    "X32": "short-term debts compared with the cost of goods",
    "X33": "running costs versus short-term debts",
    "X34": "running costs versus total debts",
    "X35": "sales profit compared with company size",
    "X36": "sales generated from the company's assets",
    "X37": "quick assets versus long-term debts",
    "X38": "long-term funding compared with company size",
    "X39": "sales profit on each sale",
    "X40": "cash-like assets versus short-term debts",
    "X41": "debts compared with cash-like operating profit",
    "X42": "operating profit on each sale",
    "X43": "how long it takes to turn stock and invoices into cash",
    "X44": "how many days customers take to pay",
    "X45": "profit compared with stock",
    "X46": "whether short-term debts can be paid without selling stock",
    "X47": "how many days of stock the company is holding",
    "X48": "cash-like operating profit compared with company size",
    "X49": "cash-like operating profit on each sale",
    "X50": "current assets versus all debts",
    "X51": "short-term debts compared with company size",
    "X52": "short-term debts versus the cost of goods",
    "X53": "owners' funds versus buildings and machines",
    "X54": "long-term funding versus buildings and machines",
    "X55": "spare short-term money (working capital)",
    "X56": "gross margin on sales",
    "X57": "spare liquid money versus remaining costs",
    "X58": "how much of each sale is eaten by costs",
    "X59": "long-term debts compared with owners' funds",
    "X60": "how quickly stock is sold",
    "X61": "how quickly customers pay",
    "X62": "short-term debts compared with a year of sales",
    "X63": "sales compared with short-term debts",
    "X64": "sales generated from buildings and machines",
}


def _num(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _div(numerator, denominator):
    """Safe divide. Zero or missing denominator → None (later imputed)."""
    num, den = _num(numerator), _num(denominator)
    if num is None or den is None or den == 0:
        return None
    return num / den


def _sub(left, right):
    a, b = _num(left), _num(right)
    if a is None or b is None:
        return None
    return a - b


def _add(left, right):
    a, b = _num(left), _num(right)
    if a is None or b is None:
        return None
    return a + b


def statement_to_ratios(statement: dict) -> dict:
    """
    Compute every ratio we can from raw statement amounts.

    Missing pieces stay None. The saved sklearn imputer fills them.
    """
    s = {key: _num(statement.get(key)) for key in STATEMENT_FIELD_NAMES}

    assets = s["total_assets"]
    debts = s["total_liabilities"]
    equity = s["equity"]
    if equity is None and assets is not None and debts is not None:
        equity = assets - debts

    current_assets = s["current_assets"]
    short_debt = s["short_term_liabilities"]
    inventory = s["inventory"]
    cash = s["cash"]
    receivables = s["receivables"]
    fixed = s["fixed_assets"]
    long_debt = s["long_term_liabilities"]
    retained = s["retained_earnings"]

    sales = s["sales"]
    last_sales = s["last_year_sales"]
    net_profit = s["net_profit"]
    operating = s["operating_profit"]
    interest = s["financial_expenses"]
    gross = s["gross_profit"]
    depreciation = s["depreciation"]
    cogs = s["cost_of_products_sold"]
    opex = s["operating_expenses"]
    profit_sales = s["profit_on_sales"]

    working_capital = _sub(current_assets, short_debt)
    ebit = operating
    ebitda = _sub(operating, depreciation)  # dataset definition
    constant_capital = _add(equity, long_debt)
    cash_like_profit = _add(gross, depreciation)
    op_plus_dep = _add(operating, depreciation)
    total_costs = _add(cogs, opex)

    ratios = {name: None for name in FEATURE_NAMES}
    ratios["X1"] = _div(net_profit, assets)
    ratios["X2"] = _div(debts, assets)
    ratios["X3"] = _div(working_capital, assets)
    ratios["X4"] = _div(current_assets, short_debt)
    if (cash is not None or receivables is not None) and short_debt is not None:
        x5 = _div((cash or 0) + (receivables or 0) - short_debt, _sub(opex, depreciation))
        ratios["X5"] = x5 * 365 if x5 is not None else None
    ratios["X6"] = _div(retained, assets)
    ratios["X7"] = _div(ebit, assets)
    ratios["X8"] = _div(equity, debts)
    ratios["X9"] = _div(sales, assets)
    ratios["X10"] = _div(equity, assets)
    ratios["X11"] = _div((gross + (interest or 0)) if gross is not None else None, assets)
    ratios["X12"] = _div(gross, short_debt)
    ratios["X13"] = _div(cash_like_profit, sales)
    ratios["X14"] = _div(_add(gross, interest), assets)
    ratios["X15"] = _div((debts * 365) if debts is not None else None, cash_like_profit)
    ratios["X16"] = _div(cash_like_profit, debts)
    ratios["X17"] = _div(assets, debts)
    ratios["X18"] = _div(gross, assets)
    ratios["X19"] = _div(gross, sales)
    ratios["X20"] = _div((inventory * 365) if inventory is not None else None, sales)
    ratios["X21"] = _div(sales, last_sales)
    ratios["X22"] = _div(operating, assets)
    ratios["X23"] = _div(net_profit, sales)
    # X24 needs 3-year gross profit — we do not ask for that.
    ratios["X26"] = _div(_add(net_profit, depreciation), debts)
    ratios["X27"] = _div(operating, interest)
    ratios["X28"] = _div(working_capital, fixed)
    ratios["X29"] = math.log10(assets) if assets is not None and assets > 0 else None
    ratios["X30"] = _div(_sub(debts, cash), sales)
    ratios["X31"] = _div(_add(gross, interest), sales)
    ratios["X32"] = _div((short_debt * 365) if short_debt is not None else None, cogs)
    ratios["X33"] = _div(opex, short_debt)
    ratios["X34"] = _div(opex, debts)
    ratios["X35"] = _div(profit_sales, assets)
    ratios["X36"] = _div(sales, assets)
    ratios["X37"] = _div(_sub(current_assets, inventory), long_debt)
    ratios["X38"] = _div(constant_capital, assets)
    ratios["X39"] = _div(profit_sales, sales)
    ratios["X40"] = _div(_sub(_sub(current_assets, inventory), receivables), short_debt)
    if op_plus_dep is not None:
        ratios["X41"] = _div(debts, op_plus_dep * (12 / 365))
    ratios["X42"] = _div(operating, sales)
    ratios["X44"] = _div((receivables * 365) if receivables is not None else None, sales)
    if ratios["X44"] is not None and ratios["X20"] is not None:
        ratios["X43"] = ratios["X44"] + ratios["X20"]
    ratios["X45"] = _div(net_profit, inventory)
    ratios["X46"] = _div(_sub(current_assets, inventory), short_debt)
    ratios["X47"] = _div((inventory * 365) if inventory is not None else None, cogs)
    ratios["X48"] = _div(ebitda, assets)
    ratios["X49"] = _div(ebitda, sales)
    ratios["X50"] = _div(current_assets, debts)
    ratios["X51"] = _div(short_debt, assets)
    ratios["X52"] = _div((short_debt * 365) if short_debt is not None else None, cogs)
    ratios["X53"] = _div(equity, fixed)
    ratios["X54"] = _div(constant_capital, fixed)
    ratios["X55"] = working_capital
    ratios["X56"] = _div(_sub(sales, cogs), sales)
    ratios["X57"] = _div(
        _sub(_sub(current_assets, inventory), short_debt),
        _sub(_sub(sales, gross), depreciation),
    )
    ratios["X58"] = _div(total_costs, sales)
    ratios["X59"] = _div(long_debt, equity)
    ratios["X60"] = _div(sales, inventory)
    ratios["X61"] = _div(sales, receivables)
    ratios["X62"] = _div((short_debt * 365) if short_debt is not None else None, sales)
    ratios["X63"] = _div(sales, short_debt)
    ratios["X64"] = _div(sales, fixed)

    return {name: ratios.get(name) for name in FEATURE_NAMES}


def count_computed_ratios(ratios: dict) -> int:
    return sum(value is not None for value in ratios.values())


def factor_summary(level: str, feature: str) -> str:
    """One line a non-specialist can read on the result card."""
    label = LAYMAN_LABELS.get(feature, feature)
    if level == "Missing":
        return f"A typical value was used for {label}"
    if level == "High":
        return f"Higher than typical: {label}"
    if level == "Low":
        return f"Lower than typical: {label}"
    return label


def ratios_to_statement(ratios: dict) -> dict:
    """
    Rebuild approximate statement amounts from a real company's ratios.

    Used only so the 'example' buttons can fill the simple form.
    Scale comes from X29 = log10(total assets) in the UCI data.
    """
    def r(name):
        value = ratios.get(name)
        return _num(value)

    x29 = r("X29")
    assets = 10 ** x29 if x29 is not None else 1_000_000.0
    debts = (r("X2") or 0) * assets
    equity = (r("X10") * assets) if r("X10") is not None else assets - debts
    short_debt = (r("X51") * assets) if r("X51") is not None else None
    current_assets = (r("X4") * short_debt) if r("X4") is not None and short_debt else None
    sales = (r("X9") * assets) if r("X9") is not None else None
    net_profit = (r("X1") * assets) if r("X1") is not None else None
    operating = (r("X22") * assets) if r("X22") is not None else None
    gross = (r("X18") * assets) if r("X18") is not None else None
    retained = (r("X6") * assets) if r("X6") is not None else None
    working_capital = r("X55") if r("X55") is not None else ((r("X3") or 0) * assets)
    inventory = _div(sales, r("X60")) if sales is not None else None
    receivables = _div(sales, r("X61")) if sales is not None else None
    cash = None
    if current_assets is not None and inventory is not None and receivables is not None and short_debt is not None and r("X40") is not None:
        cash = r("X40") * short_debt
    interest = _div(operating, r("X27")) if operating is not None else None
    depreciation = None
    if r("X26") is not None and net_profit is not None and debts:
        depreciation = r("X26") * debts - net_profit
    last_sales = _div(sales, r("X21")) if sales is not None else None
    fixed = _div(sales, r("X64")) if sales is not None else _div(working_capital, r("X28"))
    long_debt = (r("X59") * equity) if r("X59") is not None and equity is not None else None
    cogs = (sales * (1 - r("X56"))) if sales is not None and r("X56") is not None else None
    opex = (r("X34") * debts) if r("X34") is not None else None
    profit_sales = (r("X35") * assets) if r("X35") is not None else None

    def money(value):
        if value is None:
            return None
        return round(float(value), 2)

    return {
        "total_assets": money(assets),
        "total_liabilities": money(debts),
        "equity": money(equity),
        "current_assets": money(current_assets),
        "short_term_liabilities": money(short_debt),
        "inventory": money(inventory),
        "cash": money(cash),
        "receivables": money(receivables),
        "fixed_assets": money(fixed),
        "long_term_liabilities": money(long_debt),
        "retained_earnings": money(retained),
        "sales": money(sales),
        "last_year_sales": money(last_sales),
        "net_profit": money(net_profit),
        "operating_profit": money(operating),
        "financial_expenses": money(interest),
        "gross_profit": money(gross),
        "depreciation": money(depreciation),
        "cost_of_products_sold": money(cogs),
        "operating_expenses": money(opex),
        "profit_on_sales": money(profit_sales),
    }
