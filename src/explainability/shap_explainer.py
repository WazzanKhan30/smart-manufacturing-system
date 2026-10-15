"""SHAP explanations for the saved failure model."""
from __future__ import annotations
import warnings

warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed",
    category=UserWarning,
)
import numpy as np
import pandas as pd
import shap

from src.prediction.failure_model import FailureModel


class FailureExplainer:
    """Wraps shap.TreeExplainer around the saved LightGBM model.

    SHAP values are in log-odds units (raw margin of the class-weighted model).
    They describe what the model uses, not physical causes.
    """

    def __init__(self, model: FailureModel):
        self.model = model
        self.explainer = shap.TreeExplainer(model.estimator)
        names = model.preprocessor.get_feature_names_out()
        # "num__Torque [Nm]" -> "Torque [Nm]", "cat__Type_L" -> "Type_L"
        self.feature_names = [n.split("__", 1)[1] for n in names]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self.model._validate(X)
        Xt = self.model.preprocessor.transform(X)
        return pd.DataFrame(Xt, columns=self.feature_names, index=X.index)

    def shap_values(self, X: pd.DataFrame):
        """Return (transformed features, SHAP matrix, base value)."""
        Xt = self.transform(X)
        sv = self.explainer.shap_values(Xt.values)
        if isinstance(sv, list):  # older shap versions: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:  # (rows, features, classes)
            sv = sv[:, :, 1]
        base = float(np.asarray(self.explainer.expected_value).ravel()[-1])
        return Xt, sv, base

    def raw_margin(self, Xt: pd.DataFrame) -> np.ndarray:
        return self.model.estimator.predict(Xt.values, raw_score=True)

    def group_by_feature(self, sv: np.ndarray) -> pd.DataFrame:
        """Sum one-hot Type columns back into a single 'Type' column."""
        df = pd.DataFrame(sv, columns=self.feature_names)
        type_cols = [c for c in df.columns if c.startswith("Type_")]
        df["Type"] = df[type_cols].sum(axis=1)
        return df.drop(columns=type_cols)

    def explain_row(self, X_row: pd.DataFrame, top_k: int = 5) -> dict:
        """Structured explanation for ONE row (used later by the agents)."""
        if len(X_row) != 1:
            raise ValueError("explain_row expects exactly one row")
        Xt, sv, base = self.shap_values(X_row)
        grouped = self.group_by_feature(sv).iloc[0]
        margin = float(self.raw_margin(Xt)[0])
        contributions = [
            {"feature": name, "shap": float(val),
             "direction": "raises risk" if val > 0 else "lowers risk",
             "value": X_row.iloc[0][name] if name in X_row.columns else None}
            for name, val in grouped.sort_values(key=np.abs, ascending=False).items()
        ]
        return {
            "base_value": base,
            "raw_margin": margin,
            "risk_score": float(1 / (1 + np.exp(-margin))),
            "top_contributions": contributions[:top_k],
        }
        