"""Metrics for RUL prediction, including the NASA PHM08 scoring function."""
from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.mean(np.abs(d)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 score: d = predicted - true. Late (d>0) is penalised more.

    s = sum(exp(-d/13) - 1) for d < 0 ; sum(exp(d/10) - 1) for d >= 0.
    Lower is better.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))