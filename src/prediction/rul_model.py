"""Load and use the saved C-MAPSS RUL model (simulated turbofan data)."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.data.cmapss import ALL_COLUMNS
from src.features.rul_features import build_features

MIN_RELIABLE_HISTORY = 30  # cycles; shorter histories are flagged


class RulModel:
    """Saved LightGBM regressor plus the feature recipe.

    Predictions are capped at `cap` cycles by construction.
    """

    def __init__(self, estimator, feature_columns: list[str], cap: int, metadata: dict):
        self.estimator = estimator
        self.feature_columns = feature_columns
        self.cap = int(cap)
        self.metadata = metadata

    @classmethod
    def load(cls, path) -> "RulModel":
        # joblib uses pickle: only load model files you created yourself.
        art = joblib.load(Path(path))
        return cls(art["estimator"], art["feature_columns"], art["cap"], art["metadata"])

    @staticmethod
    def _validate(history: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in ALL_COLUMNS if c not in history.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        if history[ALL_COLUMNS].isna().any().any():
            raise ValueError("History contains missing values")
        if history["unit"].nunique() != 1:
            raise ValueError("History must contain exactly one engine")
        if not history["cycle"].is_monotonic_increasing or history["cycle"].duplicated().any():
            raise ValueError("Cycles must be strictly increasing")
        return history

    def predict_history(self, history: pd.DataFrame) -> dict:
        """Predict RUL after the last cycle in `history` (one engine)."""
        history = self._validate(history)
        feats, _ = build_features(history, use_settings=False)
        last = feats.iloc[[-1]]
        pred = float(self.estimator.predict(last[self.feature_columns])[0])
        n = len(history)
        return {
            "predicted_rul_cycles": max(0.0, pred),
            "at_cap": pred >= self.cap - 1,
            "history_cycles": n,
            "short_history_warning": n < MIN_RELIABLE_HISTORY,
        }