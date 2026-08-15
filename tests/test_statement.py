"""
Tests for converting everyday accounts into model ratios.

Why: the dashboard no longer asks for X1–X64. These checks prove
the conversion is correct and that a zero denominator becomes missing.
"""

from src.statement_inputs import count_computed_ratios, statement_to_ratios


def test_basic_ratios_from_plain_numbers():
    ratios = statement_to_ratios(
        {
            "total_assets": 1000,
            "total_liabilities": 400,
            "net_profit": 50,
            "sales": 800,
            "operating_profit": 80,
            "financial_expenses": 20,
            "current_assets": 300,
            "short_term_liabilities": 150,
            "inventory": 50,
        }
    )
    assert ratios["X1"] == 0.05
    assert ratios["X2"] == 0.4
    assert ratios["X10"] == 0.6  # equity inferred as 1000 - 400
    assert ratios["X23"] == 50 / 800
    assert ratios["X27"] == 4.0
    assert ratios["X46"] == (300 - 50) / 150
    assert count_computed_ratios(ratios) >= 10


def test_zero_denominator_becomes_missing():
    ratios = statement_to_ratios({"total_assets": 0, "total_liabilities": 100, "net_profit": 10})
    assert ratios["X1"] is None
    assert ratios["X2"] is None


def test_blank_input_computes_nothing():
    ratios = statement_to_ratios({})
    assert count_computed_ratios(ratios) == 0
