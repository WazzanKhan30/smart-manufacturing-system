"""Adapters for model explanation and bearing-health scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents.contracts import (
    BearingHealthOutput,
    BearingInput,
    FailureExplanation,
    FailureInput,
)
from src.explainability.shap_explainer import FailureExplainer
from src.prediction.bearing_health import BearingHealthScorer


def explain_failure(
    sample: FailureInput,
    explainer: FailureExplainer,
) -> FailureExplanation:
    features = pd.DataFrame([sample.model_features()])
    result = explainer.explain_row(features)
    return FailureExplanation.model_validate(result)


def score_bearing(
    sample: BearingInput,
    initial_streaks: list[int] | None = None,
    scorer: BearingHealthScorer | None = None,
) -> BearingHealthOutput:
    scorer = scorer or BearingHealthScorer()
    if initial_streaks is not None:
        scorer.restore_streaks(initial_streaks)
    result = scorer.score_snapshot(np.asarray(sample.snapshot, dtype=float))
    return BearingHealthOutput(
        bearings=result["bearings"],
        limits=result["limits"],
        streaks=scorer.snapshot_streaks(),
        data_origin=sample.provenance.origin,
    )
