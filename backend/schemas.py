"""
Pydantic request/response models for the prediction API.

Why this file exists:
  FastAPI uses these classes to reject malformed JSON before it reaches
  the model. Each financial ratio is a named field (X1..X64).

Input: JSON body from the dashboard or curl.
Output: a validated object the backend turns into a pandas row.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.features import FEATURE_INFO, FEATURE_NAMES


class _PredictBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


_fields = {}
for _name in FEATURE_NAMES:
    info = FEATURE_INFO[_name]
    _fields[_name] = (
        Optional[float],
        Field(default=None, description=f"{info['formula']}. {info['plain']}"),
    )

PredictRequest = create_model("PredictRequest", __base__=_PredictBase, **_fields)


class StatementRequest(BaseModel):
    """Everyday accounting amounts. Any field may be left blank."""

    model_config = ConfigDict(extra="forbid")

    total_assets: Optional[float] = Field(None, description="Everything the company owns")
    total_liabilities: Optional[float] = Field(None, description="Total debts")
    current_assets: Optional[float] = None
    short_term_liabilities: Optional[float] = None
    inventory: Optional[float] = None
    cash: Optional[float] = None
    sales: Optional[float] = None
    net_profit: Optional[float] = None
    operating_profit: Optional[float] = None
    financial_expenses: Optional[float] = None
    equity: Optional[float] = None
    receivables: Optional[float] = None
    fixed_assets: Optional[float] = None
    long_term_liabilities: Optional[float] = None
    retained_earnings: Optional[float] = None
    gross_profit: Optional[float] = None
    depreciation: Optional[float] = None
    last_year_sales: Optional[float] = None
    cost_of_products_sold: Optional[float] = None
    operating_expenses: Optional[float] = None
    profit_on_sales: Optional[float] = None


class Factor(BaseModel):
    feature: str
    formula: str
    plain: str = ""
    summary: str = ""
    level: str
    impact: float
    direction: str


class PredictResponse(BaseModel):
    prediction: int = Field(..., description="1 = predicted high bankruptcy risk, 0 = low risk")
    risk_level: str
    probability: float = Field(..., ge=0, le=1)
    threshold: float
    model: str
    top_factors: list[Factor]
    n_ratios_from_your_numbers: Optional[int] = None
    note: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
