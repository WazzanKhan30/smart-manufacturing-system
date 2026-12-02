"""Adapters from typed workflow inputs to the saved prediction models."""
from __future__ import annotations

import pandas as pd

from src.agents.contracts import FailureInput, FailurePrediction, RulInput, RulPrediction
from src.prediction.failure_model import FailureModel
from src.prediction.rul_model import RulModel


def predict_failure(
    sample: FailureInput,
    model: FailureModel,
) -> FailurePrediction:
    features = pd.DataFrame([sample.model_features()])
    prediction = model.predict(features).iloc[0]
    return FailurePrediction(
        risk_score=float(prediction["risk_score"]),
        alert=bool(prediction["alert"]),
        threshold=model.threshold,
    )


def predict_rul(
    history: RulInput,
    model: RulModel,
) -> RulPrediction:
    prediction = model.predict_history(pd.DataFrame(history.records))
    return RulPrediction(
        predicted_rul_cycles=prediction["predicted_rul_cycles"],
        at_cap=prediction["at_cap"],
        history_cycles=prediction["history_cycles"],
        short_history_warning=prediction["short_history_warning"],
        cap_cycles=model.cap,
        data_origin=history.provenance.origin,
    )
