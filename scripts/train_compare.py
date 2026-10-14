"""Phase 4a: compare failure classifiers on one fixed split.

Run from the project root with the virtual environment active:
    python scripts\\train_compare.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.loader import feature_target_split, load_ai4i
from src.data.paths import PROJECT_ROOT
from src.training.evaluate import best_f1_threshold, measure_latency, metrics_at_threshold
from src.training.models import MODEL_FACTORIES, RANDOM_STATE

RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
N_SPLITS = 5


def cv_out_of_fold(factory, X, y, skf):
    """Out-of-fold scores on the training data, plus per-fold PR-AUC."""
    oof = np.zeros(len(y))
    fold_pr = []
    for train_idx, val_idx in skf.split(X, y):
        bundle = factory().fit(X.iloc[train_idx], y.iloc[train_idx])
        scores = bundle.predict_proba_pos(X.iloc[val_idx])
        oof[val_idx] = scores
        fold_pr.append(average_precision_score(y.iloc[val_idx], scores))
    return oof, fold_pr


def save_environment() -> None:
    packages = ["pandas", "numpy", "scikit-learn", "lightgbm", "catboost"]
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {p: version(p) for p in packages},
        "random_state": RANDOM_STATE,
    }
    (RESULTS_DIR / "phase4_environment.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ai4i()
    X, y = feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)
    print(f"Train: {len(X_train)} rows, {int(y_train.sum())} failures")
    print(f"Test : {len(X_test)} rows, {int(y_test.sum())} failures")

    print("\n=== Environment ===")
    save_environment()

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, factory in MODEL_FACTORIES.items():
        print(f"\n--- {name} ---")
        oof, fold_pr = cv_out_of_fold(factory, X_train, y_train, skf)
        threshold = best_f1_threshold(y_train, oof)
        print(f"CV PR-AUC per fold: {np.round(fold_pr, 3)}")
        print(f"Threshold chosen on out-of-fold data: {threshold:.4f}")

        t0 = time.perf_counter()
        final = factory().fit(X_train, y_train)
        train_seconds = time.perf_counter() - t0

        test_scores = final.predict_proba_pos(X_test)
        at_default = metrics_at_threshold(y_test, test_scores, 0.5)
        at_chosen = metrics_at_threshold(y_test, test_scores, threshold)
        latency = measure_latency(final, X_test)

        for label, m in (("thr_0.5", at_default), ("thr_chosen", at_chosen)):
            rows.append({
                "model": name,
                "threshold_rule": label,
                **m,
                "cv_pr_auc_mean": float(np.mean(fold_pr)),
                "cv_pr_auc_std": float(np.std(fold_pr)),
                "train_seconds": train_seconds,
                **latency,
            })

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "phase4_comparison.csv", index=False)

    print("\n=== Test-set results (threshold chosen on validation only) ===")
    cols = ["model", "threshold", "precision", "recall", "f1", "pr_auc",
            "roc_auc", "tn", "fp", "fn", "tp"]
    chosen = results[results["threshold_rule"] == "thr_chosen"]
    print(chosen[cols].round(3).to_string(index=False))

    print("\n=== Same models at the default 0.5 threshold ===")
    default = results[results["threshold_rule"] == "thr_0.5"]
    print(default[cols].round(3).to_string(index=False))

    print("\n=== Cross-validation and speed ===")
    speed_cols = ["model", "cv_pr_auc_mean", "cv_pr_auc_std", "train_seconds",
                  "latency_single_median_ms", "latency_single_p95_ms",
                  "latency_batch_per_row_ms"]
    print(chosen[speed_cols].round(4).to_string(index=False))

    print(f"\nSaved: {(RESULTS_DIR / 'phase4_comparison.csv').relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())