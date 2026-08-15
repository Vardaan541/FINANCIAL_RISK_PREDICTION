"""
Load the real UCI Polish Companies Bankruptcy dataset (3-year case).

Why this file exists:
  The project must train on real data, not fake financial ratios.
  This module downloads the official UCI set, keeps only the 3-year
  forecasting case, and returns a clean table of X1..X64 plus the target.

Input: none (downloads/caches the official dataset).
Output: pandas DataFrame with columns X1..X64 and `bankrupt` (0/1).
"""

from __future__ import annotations

import io
import zipfile
from urllib.request import urlopen

import pandas as pd

from src.config import CACHE_CSV, DATA_DIR, FORECAST_YEAR, UCI_DATASET_ID
from src.features import FEATURE_NAMES

UCI_CSV_URL = "https://archive.ics.uci.edu/static/public/365/data.csv"
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/365/"
    "polish+companies+bankruptcy+data.zip"
)


def load_dataset(force_download: bool = False) -> pd.DataFrame:
    """
    Return the 3-year Polish bankruptcy table.

    Rows = one company's financial ratios in the 3rd year of the
    forecasting window. Target = whether that company went bankrupt
    within the next 3 years.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_CSV.exists() and not force_download:
        df = pd.read_csv(CACHE_CSV)
        return _validate(df)

    df = None
    errors = []

    try:
        df = _from_ucimlrepo()
    except Exception as exc:  # noqa: BLE001 - fallback is intentional
        errors.append(f"ucimlrepo: {exc}")

    if df is None:
        try:
            df = _from_uci_csv()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"UCI CSV: {exc}")

    if df is None:
        try:
            df = _from_uci_zip()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"UCI ZIP/ARFF: {exc}")

    if df is None:
        raise RuntimeError(
            "Could not download the UCI Polish bankruptcy dataset. "
            "Tried ucimlrepo, the UCI CSV, and the UCI ZIP. Errors:\n- "
            + "\n- ".join(errors)
        )

    df = _validate(df)
    df.to_csv(CACHE_CSV, index=False)
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the loaded table into features X and target y."""
    X = df[FEATURE_NAMES].copy()
    y = df["bankrupt"].astype(int)
    return X, y


def _from_ucimlrepo() -> pd.DataFrame:
    """Preferred path: official Python helper for UCI datasets."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    original = dataset.data.original.copy()
    return _standardize(original, source="ucimlrepo")


def _from_uci_csv() -> pd.DataFrame:
    """Direct CSV from the UCI dataset page (all years + a year column)."""
    with urlopen(UCI_CSV_URL, timeout=120) as response:
        raw = response.read()
    df = pd.read_csv(io.BytesIO(raw))
    return _standardize(df, source="uci_csv")


def _from_uci_zip() -> pd.DataFrame:
    """Fallback: original ARFF files inside the UCI zip (3year.arff)."""
    from scipy.io import arff

    with urlopen(UCI_ZIP_URL, timeout=120) as response:
        raw = response.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        member = _find_arff_member(zf.namelist())
        with zf.open(member) as handle:
            array, _meta = arff.loadarff(handle)
    df = pd.DataFrame(array)
    return _standardize(df, source="arff")


def _find_arff_member(names: list[str]) -> str:
    for name in names:
        if name.lower().endswith("3year.arff"):
            return name
    raise FileNotFoundError("3year.arff was not inside the UCI zip file.")


def _standardize(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Harmonize column names across UCI CSV / ucimlrepo / ARFF.

    Known layouts:
      - year, A1..A64, class
      - Attr1..Attr64, class
      - X1..X64, class
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    year_col = _find_column(df, {"year", "Year"})
    if year_col is not None:
        year_values = pd.to_numeric(df[year_col], errors="coerce")
        df = df.loc[year_values == FORECAST_YEAR].copy()
        df.drop(columns=[year_col], inplace=True)

    rename = {}
    for col in df.columns:
        key = col.replace(" ", "").lower()
        for i in range(1, 65):
            if key in {f"a{i}", f"attr{i}", f"x{i}", f"attribute{i}"}:
                rename[col] = f"X{i}"
                break
    df.rename(columns=rename, inplace=True)

    target_col = _find_column(df, {"class", "bankrupt", "bankruptcy", "y", "target"})
    if target_col is None:
        raise ValueError(f"No target column found. Columns={list(df.columns)}")

    y = df[target_col]
    if y.dtype == object or str(y.dtype).startswith("bytes"):
        y = y.map(lambda v: v.decode() if isinstance(v, bytes) else v)
    df["bankrupt"] = pd.to_numeric(y, errors="coerce").astype(int)
    if target_col != "bankrupt":
        df.drop(columns=[target_col], inplace=True)

    missing = [name for name in FEATURE_NAMES if name not in df.columns]
    if missing:
        raise ValueError(f"Missing expected features from {source}: {missing[:8]}")

    return df[FEATURE_NAMES + ["bankrupt"]].reset_index(drop=True)


def _find_column(df: pd.DataFrame, aliases: set[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in lower:
            return lower[alias.lower()]
    return None


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Loaded dataset is empty.")
    missing = [name for name in FEATURE_NAMES if name not in df.columns]
    if missing or "bankrupt" not in df.columns:
        raise ValueError("Cached dataset is missing required columns. Delete data/polish_3year.csv and reload.")
    if not set(df["bankrupt"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Target must be binary 0/1.")
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Small dict used by the notebook and README helpers."""
    y = df["bankrupt"]
    n = len(df)
    n_pos = int((y == 1).sum())
    return {
        "n_rows": n,
        "n_features": len(FEATURE_NAMES),
        "n_bankrupt": n_pos,
        "n_healthy": int((y == 0).sum()),
        "bankrupt_rate": float(n_pos / n) if n else 0.0,
        "missing_cells": int(df[FEATURE_NAMES].isna().sum().sum()),
    }
