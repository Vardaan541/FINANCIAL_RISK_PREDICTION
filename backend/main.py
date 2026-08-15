"""
FastAPI application.

Why this file exists:
  Wraps the trained pipeline in two small HTTP endpoints plus a static
  dashboard. No extra services — one process is enough for a college demo.

Run from the project root:
  uvicorn backend.main:app --reload

Input: HTTP requests.
Output: JSON predictions and the HTML dashboard.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas import HealthResponse, PredictRequest, PredictResponse, StatementRequest  # noqa: E402
from src.config import FRONTEND_DIR, METRICS_PATH, PLOTS_DIR, SAMPLES_PATH, SHAP_GLOBAL_PATH  # noqa: E402
from src.features import FEATURE_INFO, FEATURE_NAMES, feature_groups  # noqa: E402
from src.predict import artifacts_available, predict_company, predict_from_statement  # noqa: E402
from src.statement_inputs import STATEMENT_FIELDS, ratios_to_statement  # noqa: E402

app = FastAPI(
    title="Explainable Financial Distress Prediction",
    description=(
        "Predicts bankruptcy *risk* from financial ratios using a model "
        "trained on the UCI Polish Companies Bankruptcy dataset (3-year case). "
        "This is not financial advice."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")
if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")


@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness check used by tests and the dashboard."""
    return {"status": "ok", "model_loaded": artifacts_available()}


def _require_model() -> None:
    if not artifacts_available():
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not found. Run `python -m src.train` first.",
        )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: StatementRequest):
    """
    Score one company from everyday accounts (assets, debts, sales, profit).

    We convert those amounts into financial ratios, then use the same
    trained model. Blank boxes are filled with training-set typical values.
    """
    _require_model()
    values = payload.model_dump()
    if all(value is None for value in values.values()):
        raise HTTPException(status_code=422, detail="Enter at least one number from the company's accounts.")
    try:
        return predict_from_statement(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/ratios", response_model=PredictResponse)
def predict_ratios(payload: PredictRequest):
    """Advanced path: send X1–X64 ratios directly (used by tests and notebooks)."""
    _require_model()
    values = payload.model_dump()
    if all(value is None for value in values.values()):
        raise HTTPException(status_code=422, detail="Provide at least one financial ratio.")
    try:
        return predict_company(values)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/metrics")
def metrics():
    """Training results for the Model Performance page."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Train the model first (`python -m src.train`).")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/samples")
def samples():
    """Real test-set examples, also converted into simple statement amounts."""
    if not SAMPLES_PATH.exists():
        raise HTTPException(status_code=404, detail="No saved examples. Train first.")
    payload = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    for sample in payload.values():
        sample["statement"] = ratios_to_statement(sample.get("values", {}))
    return payload


@app.get("/statement-fields")
def statement_fields():
    """Labels and hints for the simple dashboard form."""
    return {"fields": STATEMENT_FIELDS}


@app.get("/features")
def features():
    """Feature dictionary for the form labels."""
    return {
        "names": FEATURE_NAMES,
        "info": FEATURE_INFO,
        "groups": feature_groups(),
        "statement_fields": STATEMENT_FIELDS,
    }


@app.get("/shap-global")
def shap_global():
    if not SHAP_GLOBAL_PATH.exists():
        raise HTTPException(status_code=404, detail="No SHAP results yet. Train first.")
    return json.loads(SHAP_GLOBAL_PATH.read_text(encoding="utf-8"))


@app.get("/")
def frontend_home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/performance")
def frontend_performance():
    return FileResponse(FRONTEND_DIR / "performance.html")
