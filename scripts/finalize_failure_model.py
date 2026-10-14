"""Phase 4c: train the final failure model, evaluate, save, test loading.

Run from the project root with the virtual environment active:
    python scripts\\finalize_failure_model.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import feature_target_split, load_ai4i
from src.data.paths import MODELS_DIR, PROJECT_ROOT
from src.prediction.failure_model import FEATURE_COLUMNS, FailureModel
from src.training.evaluate import metrics_at_threshold
from src.training.models import MODEL_FACTORIES, RANDOM_STATE

MODEL_NAME = "lightgbm"
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
MODEL_PATH = MODELS_DIR / "failure_lightgbm.joblib"
META_PATH = MODELS_DIR / "failure_lightgbm_metadata.json"


def choose_threshold() -> tuple[float, float]:
    """Rule B: threshold with the highest mean out-of-fold F1 (from 4b)."""
    tab = pd.read_csv(RESULTS_DIR / "phase4b_threshold_table.csv")
    tab = tab[tab["model"] == MODEL_NAME]
    row = tab.loc[tab["f1"].idxmax()]
    return float(row["threshold"]), float(row["f1"])


def bootstrap_ci(y, scores, thr, n=1000, seed=RANDOM_STATE) -> dict:
    """95% percentile intervals from resampling the test rows."""
    rng = np.random.default_rng(seed)
    y, scores = np.asarray(y), np.asarray(scores)
    keys = ("precision", "recall", "f1", "pr_auc")
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        m = metrics_at_threshold(y[idx], scores[idx], thr)
        for k in keys:
            vals[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in vals.items()}


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ai4i()
    X, y = feature_target_split(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)

    threshold, oof_f1 = choose_threshold()
    print(f"Threshold from 4b (max mean OOF F1): {threshold:.3f} (OOF F1 {oof_f1:.3f})")

    bundle = MODEL_FACTORIES[MODEL_NAME]().fit(X_train, y_train)

    metadata = {
        "model": MODEL_NAME,
        "threshold": threshold,
        "threshold_rule": "max mean F1 on out-of-fold predictions, "
                          "5-fold x 3 repeats, grid step 0.025",
        "scores_are_calibrated": False,
        "n_train": int(len(X_train)),
        "n_train_failures": int(y_train.sum()),
        "feature_columns": FEATURE_COLUMNS,
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "packages": {p: version(p) for p in
                     ("pandas", "numpy", "scikit-learn", "lightgbm", "joblib")},
        "data_note": "AI4I 2020 is SYNTHETIC data",
    }
    joblib.dump({"preprocessor": bundle.preprocessor, "estimator": bundle.estimator,
                 "threshold": threshold, "metadata": metadata}, MODEL_PATH)
    META_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Saved {MODEL_PATH.relative_to(PROJECT_ROOT)} "
          f"({MODEL_PATH.stat().st_size / 1024:.0f} KB)")

    print("\n=== Test set (2,000 rows, 68 failures) ===")
    test_scores = bundle.predict_proba_pos(X_test)
    m = metrics_at_threshold(y_test, test_scores, threshold)
    print(f"precision {m['precision']:.3f} | recall {m['recall']:.3f} | "
          f"F1 {m['f1']:.3f} | PR-AUC {m['pr_auc']:.3f} | ROC-AUC {m['roc_auc']:.3f}")
    print(f"Confusion: TN {m['tn']}  FP {m['fp']}  FN {m['fn']}  TP {m['tp']}")

    print("\n=== Bootstrap 95% intervals (1000 resamples of test rows) ===")
    for k, (lo, hi) in bootstrap_ci(y_test, test_scores, threshold).items():
        print(f"{k:<10} {lo:.3f} to {hi:.3f}")

    print("\n=== Loading test ===")
    loaded = FailureModel.load(MODEL_PATH)
    reloaded_scores = loaded.score(X_test)
    same = np.allclose(reloaded_scores, test_scores, atol=1e-12)
    print(f"Reloaded scores identical to in-memory scores: {same}")
    print("Single-row prediction:")
    print(loaded.predict(X_test.iloc[[0]]).to_string(index=False))
    try:
        bad = X_test.iloc[[0]].copy()
        bad["Type"] = "X"
        loaded.predict(bad)
        print("Invalid Type NOT rejected (unexpected)")
        return 1
    except ValueError as exc:
        print(f"Invalid Type rejected: {exc}")

    print("\nLOAD TEST PASSED" if same else "\nLOAD TEST FAILED")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())