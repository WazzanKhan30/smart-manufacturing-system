"""Reusable loading and column definitions for the AI4I 2020 dataset."""
from __future__ import annotations

import pandas as pd

from src.data.paths import AI4I_CSV

# Column names taken from the real CSV (verified in Phase 2).
ID_COLUMNS = ["UDI", "Product ID"]
CATEGORICAL_COLUMNS = ["Type"]
SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

ALL_EXPECTED_COLUMNS = (
    ID_COLUMNS
    + CATEGORICAL_COLUMNS
    + SENSOR_COLUMNS
    + [TARGET_COLUMN]
    + FAILURE_MODE_COLUMNS
)


def load_ai4i(path=AI4I_CSV) -> pd.DataFrame:
    """Load the raw AI4I CSV and check that the expected columns exist."""
    df = pd.read_csv(path)
    missing = [c for c in ALL_EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from CSV: {missing}")
    return df


def feature_target_split(df: pd.DataFrame):
    """Return (X, y) with identifiers and failure-mode columns removed.

    Failure-mode columns are dropped on purpose: they describe WHY a machine
    failed, so using them as inputs would leak the target.
    """
    feature_cols = CATEGORICAL_COLUMNS + SENSOR_COLUMNS
    return df[feature_cols].copy(), df[TARGET_COLUMN].copy()