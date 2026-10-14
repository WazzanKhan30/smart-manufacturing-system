"""Metrics, threshold selection and latency measurement."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, scores) -> float:
    """Threshold that maximizes F1 on the given (validation) predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]  # align with thresholds
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def metrics_at_threshold(y_true, scores, threshold: float) -> dict:
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def measure_latency(bundle, X, n_calls: int = 200, warmup: int = 10) -> dict:
    """Latency of predict (preprocessing + model), single row and batch."""
    rows = [X.iloc[[i % len(X)]] for i in range(n_calls + warmup)]
    for r in rows[:warmup]:
        bundle.predict_proba_pos(r)
    times_ms = []
    for r in rows[warmup:]:
        t0 = time.perf_counter()
        bundle.predict_proba_pos(r)
        times_ms.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    bundle.predict_proba_pos(X)
    batch_ms = (time.perf_counter() - t0) * 1000

    return {
        "latency_single_median_ms": float(np.median(times_ms)),
        "latency_single_p95_ms": float(np.percentile(times_ms, 95)),
        "latency_batch_per_row_ms": batch_ms / len(X),
    }