"""Phase 4b: repeated CV, threshold analysis, calibration, latency diagnosis.

Run from the project root with the virtual environment active:
    python scripts\\analyze_models.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from src.data.loader import feature_target_split, load_ai4i
from src.data.paths import PROJECT_ROOT
from src.training.evaluate import measure_latency, metrics_at_threshold
from src.training.models import MODEL_FACTORIES, RANDOM_STATE

RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
CANDIDATES = ["random_forest", "lightgbm", "catboost"]
N_SPLITS, N_REPEATS = 5, 3
GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def repeated_cv(factory, X, y, splits):
    """Return (oof[repeat] arrays, per-fold PR-AUC list) for one model."""
    oof = np.zeros((N_REPEATS, len(y)))
    fold_pr = []
    for i, (tr, va) in enumerate(splits):
        bundle = factory().fit(X.iloc[tr], y.iloc[tr])
        scores = bundle.predict_proba_pos(X.iloc[va])
        oof[i // N_SPLITS, va] = scores
        fold_pr.append(average_precision_score(y.iloc[va], scores))
    return oof, np.array(fold_pr)


def threshold_table(y, oof) -> pd.DataFrame:
    """Metrics at each grid threshold, averaged over repeats."""
    rows = []
    for t in GRID:
        per_rep = pd.DataFrame(
            [metrics_at_threshold(y, oof[r], t) for r in range(oof.shape[0])]
        )
        rows.append(per_rep[["precision", "recall", "f1", "fp", "fn", "tp"]]
                    .mean().to_dict() | {"threshold": t})
    return pd.DataFrame(rows)[["threshold", "precision", "recall", "f1", "fp", "fn", "tp"]]


def platt_brier(y, scores) -> float:
    """Brier score after cross-validated Platt scaling of the raw scores."""
    s = np.clip(scores, 1e-6, 1 - 1e-6)
    logit = np.log(s / (1 - s)).reshape(-1, 1)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    p = cross_val_predict(LogisticRegression(), logit, y, cv=cv,
                          method="predict_proba")[:, 1]
    return brier_score_loss(y, p)


def time_calls(fn, n=200) -> float:
    for _ in range(10):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ai4i()
    X, y = feature_target_split(df)
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    print(f"Train: {len(X_train)} rows, {int(y_train.sum())} failures")

    rskf = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )
    splits = list(rskf.split(X_train, y_train))

    oofs, pr = {}, {}
    for name in CANDIDATES:
        t0 = time.perf_counter()
        oofs[name], pr[name] = repeated_cv(MODEL_FACTORIES[name], X_train, y_train, splits)
        print(f"{name}: {len(splits)} fits in {time.perf_counter() - t0:.1f}s")

    section("Repeated CV PR-AUC (15 folds, same folds for every model)")
    cv_df = pd.DataFrame(pr)
    print(cv_df.agg(["mean", "std", "min", "max"]).round(3).to_string())
    cv_df.to_csv(RESULTS_DIR / "phase4b_repeated_cv.csv", index=False)

    section("Paired differences in PR-AUC (A minus B, per fold)")
    for a, b in [("lightgbm", "catboost"), ("lightgbm", "random_forest"),
                 ("catboost", "random_forest")]:
        d = pr[a] - pr[b]
        print(f"{a} - {b}: mean {d.mean():+.3f}, std {d.std():.3f}, "
              f"{a} better in {(d > 0).sum()}/{len(d)} folds")
    print("Folds share training data, so these are descriptive, not a significance test.")

    leader = max(CANDIDATES, key=lambda n: pr[n].mean())
    section("Threshold analysis (rule B: maximize mean F1), out-of-fold on train")
    n_pos = int(y_train.sum())
    all_tables = []
    for name in CANDIDATES:
        tab = threshold_table(y_train, oofs[name])
        tab.insert(0, "model", name)
        all_tables.append(tab)
        best = tab.loc[tab["f1"].idxmax()]
        near = tab[tab["f1"] >= best["f1"] - 0.01]["threshold"]
        print(f"{name}: best threshold {best['threshold']:.3f} | "
              f"precision {best['precision']:.3f} recall {best['recall']:.3f} "
              f"F1 {best['f1']:.3f} | missed {best['fn']:.1f}/{n_pos}, "
              f"false alarms {best['fp']:.1f}")
        print(f"   thresholds within 0.01 F1 of the best: "
              f"{near.min():.3f} to {near.max():.3f}")
    pd.concat(all_tables).to_csv(RESULTS_DIR / "phase4b_threshold_table.csv", index=False)

    section(f"Trade-off table for the CV leader ({leader}), every 0.05")
    lead_tab = all_tables[CANDIDATES.index(leader)].drop(columns="model")
    print(lead_tab[np.isclose(lead_tab["threshold"] % 0.05, 0, atol=1e-6)
                   | np.isclose(lead_tab["threshold"] % 0.05, 0.05, atol=1e-6)]
          .round(3).to_string(index=False))

    section("Calibration (out-of-fold, train)")
    prevalence = y_train.mean()
    print(f"Prevalence {prevalence:.4f}; Brier of constant-prevalence predictor "
          f"{prevalence * (1 - prevalence):.4f}")
    fig, ax = plt.subplots(figsize=(6, 6))
    for name in CANDIDATES:
        raw = np.mean([brier_score_loss(y_train, oofs[name][r]) for r in range(N_REPEATS)])
        platt = platt_brier(y_train, oofs[name][0])
        print(f"{name}: mean score {oofs[name].mean():.4f} | Brier raw {raw:.4f} "
              f"| Brier after Platt {platt:.4f}")
        frac_pos, mean_pred = calibration_curve(
            y_train, oofs[name][0], n_bins=8, strategy="quantile"
        )
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.set_xlabel("Mean predicted score (bin)")
    ax.set_ylabel("Observed failure rate (bin)")
    ax.set_title("Reliability (out-of-fold, repeat 0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibration_oof.png", dpi=120)
    plt.close(fig)
    print("Saved docs\\figures\\calibration_oof.png")

    section("Latency diagnosis (single row, median ms, test features only)")
    rf = MODEL_FACTORIES["random_forest"]().fit(X_train, y_train)
    for n_jobs in (2, 1):
        rf.estimator.set_params(n_jobs=n_jobs)
        m = measure_latency(rf, X_test)["latency_single_median_ms"]
        print(f"random_forest n_jobs={n_jobs}: {m:.2f} ms")
    one = X_test.iloc[[0]]
    for name in ("lightgbm", "catboost"):
        b = MODEL_FACTORIES[name]().fit(X_train, y_train)
        Xt = b.preprocessor.transform(one)
        t_pre = time_calls(lambda: b.preprocessor.transform(one))
        t_mod = time_calls(lambda: b.estimator.predict_proba(Xt))
        print(f"{name}: preprocessing {t_pre:.2f} ms, model {t_mod:.2f} ms")

    print("\nSaved CSVs in docs\\results\\ (phase4b_*.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())