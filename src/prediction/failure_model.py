"""Load and use the saved failure-classification model."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.loader import CATEGORICAL_COLUMNS, SENSOR_COLUMNS

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + SENSOR_COLUMNS
VALID_TYPES = {"L", "M", "H"}


class FailureModel:
    """Saved preprocessor + LightGBM + decision threshold.

    Scores are risk scores, NOT calibrated probabilities (class-weighted model).
    """

    def __init__(self, preprocessor, estimator, threshold: float, metadata: dict):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.threshold = float(threshold)
        self.metadata = metadata

    @classmethod
    def load(cls, path) -> "FailureModel":
        # joblib uses pickle: only load model files you created yourself.
        art = joblib.load(Path(path))
        return cls(art["preprocessor"], art["estimator"],
                   art["threshold"], art["metadata"])

    @staticmethod
    def _validate(X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        X = X[FEATURE_COLUMNS].copy()
        if X.isna().any().any():
            raise ValueError("Input contains missing values")
        bad = set(X["Type"].unique()) - VALID_TYPES
        if bad:
            raise ValueError(f"Unknown Type values: {sorted(bad)}")
        return X

    def score(self, X: pd.DataFrame) -> np.ndarray:
        X = self._validate(X)
        return self.estimator.predict_proba(self.preprocessor.transform(X))[:, 1]

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        scores = self.score(X)
        return pd.DataFrame({
            "risk_score": scores,
            "alert": (scores >= self.threshold).astype(int),
        })