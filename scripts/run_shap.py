"""Phase 5: global and local SHAP explanations for the failure model.

Run from the project root with the virtual environment active:
    python scripts\\run_shap.py
"""
from __future__ import annotations
import warnings

warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed",
    category=UserWarning,
)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from src.data.loader import feature_target_split, load_ai4i
from src.data.paths import MODELS_DIR, PROJECT_ROOT
from src.explainability.shap_explainer import FailureExplainer
from src.prediction.failure_model import FailureModel
from src.training.models import RANDOM_STATE

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def save_current_figure(name: str) -> None:
    fig = plt.gcf()
    fig.savefig(FIG_DIR / name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved docs\\figures\\{name}")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_ai4i()
    X, y = feature_target_split(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    model = FailureModel.load(MODELS_DIR / "failure_lightgbm.joblib")
    exp = FailureExplainer(model)
    print(f"shap {shap.__version__}; features: {exp.feature_names}")

    section("Compute SHAP for the 2,000 test rows")
    t0 = time.perf_counter()
    Xt, sv, base = exp.shap_values(X_test)
    print(f"SHAP matrix {sv.shape} in {time.perf_counter() - t0:.2f}s; "
          f"base value (log-odds) {base:.4f}")

    section("Verification 1: additivity (base + sum(SHAP) == raw margin)")
    margin = exp.raw_margin(Xt)
    recon = base + sv.sum(axis=1)
    max_err = float(np.max(np.abs(recon - margin)))
    print(f"Max absolute difference over {len(margin)} rows: {max_err:.2e}")

    section("Verification 2: sigmoid(margin) equals the model's risk score")
    scores = model.score(X_test)
    prob_err = float(np.max(np.abs(1 / (1 + np.exp(-margin)) - scores)))
    print(f"Max absolute difference: {prob_err:.2e}")

    ok = max_err < 1e-4 and prob_err < 1e-6
    print("EXPLANATIONS CONSISTENT WITH MODEL" if ok else "MISMATCH - investigate")

    section("Global importance (mean |SHAP|, log-odds, Type columns merged)")
    grouped = exp.group_by_feature(sv)
    imp = grouped.abs().mean().sort_values(ascending=False)
    print(imp.round(4).to_string())
    imp.rename("mean_abs_shap").to_csv(RESULTS_DIR / "phase5_global_importance.csv")

    plt.figure()
    shap.summary_plot(sv, Xt, plot_type="bar", show=False)
    save_current_figure("shap_global_bar.png")
    plt.figure()
    shap.summary_plot(sv, Xt, show=False)
    save_current_figure("shap_beeswarm.png")

    section("Local explanations: three illustrative test rows")
    thr = model.threshold
    is_pos = y_test.values == 1
    cases = {
        "true_positive": np.where(is_pos & (scores >= thr))[0],
        "false_negative": np.where(is_pos & (scores < thr))[0],
        "false_positive": np.where(~is_pos & (scores >= thr))[0],
    }
    pick = {
        "true_positive": lambda i: i[np.argmax(scores[i])],
        "false_negative": lambda i: i[np.argmin(scores[i])],
        "false_positive": lambda i: i[np.argmax(scores[i])],
    }
    for label, idx in cases.items():
        if len(idx) == 0:
            print(f"{label}: none in the test set")
            continue
        i = int(pick[label](idx))
        info = exp.explain_row(X_test.iloc[[i]])
        print(f"\n{label}: test row {i}, true label {int(y_test.iloc[i])}, "
              f"risk score {info['risk_score']:.3f} (threshold {thr:.3f})")
        print(f"  inputs: {X_test.iloc[i].to_dict()}")
        for c in info["top_contributions"]:
            print(f"  {c['feature']:<26} value={c['value']!s:<8} "
                  f"SHAP {c['shap']:+.3f}  ({c['direction']})")
        explanation = shap.Explanation(
            values=sv[i], base_values=base, data=Xt.iloc[i].values,
            feature_names=exp.feature_names,
        )
        plt.figure()
        shap.plots.waterfall(explanation, show=False)
        save_current_figure(f"shap_waterfall_{label}.png")

    section("Single-row explanation latency (median of 50 calls)")
    one = X_test.iloc[[0]]
    for _ in range(5):
        exp.explain_row(one)
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        exp.explain_row(one)
        times.append((time.perf_counter() - t0) * 1000)
    print(f"median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms "
          f"(includes preprocessing; single laptop)")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())