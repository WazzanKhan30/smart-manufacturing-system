"""Phase 6c: train final RUL model, save, reload-test, plot test predictions.

Run from the project root with the virtual environment active:
    python scripts\\finalize_rul_model.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.cmapss import cap_rul, load_test, load_test_rul, load_train
from src.data.paths import MODELS_DIR, PROJECT_ROOT
from src.features.rul_features import build_features
from src.prediction.rul_model import RulModel
from src.training.rul_eval import mae, nasa_score, rmse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rul import make_model, SEED  # reuse the exact model definition

CAP = 125
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
MODEL_PATH = MODELS_DIR / "rul_lightgbm_fd001.joblib"
META_PATH = MODELS_DIR / "rul_lightgbm_fd001_metadata.json"


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw, rul_true = load_train(), load_test(), load_test_rul()
    train, feat_cols = build_features(train_raw, use_settings=False)
    model = make_model().fit(train[feat_cols], cap_rul(train["RUL"], CAP))

    metadata = {
        "model": "LightGBM regressor",
        "subset": "C-MAPSS FD001 (SIMULATED turbofan engines)",
        "cap": CAP,
        "n_train_engines": int(train["unit"].nunique()),
        "feature_columns": feat_cols,
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "packages": {p: version(p) for p in
                     ("pandas", "numpy", "scikit-learn", "lightgbm", "joblib")},
        "note": "Predictions cannot exceed the cap. Not valid for FD002-FD004 "
                "or real machinery.",
    }
    joblib.dump({"estimator": model, "feature_columns": feat_cols, "cap": CAP,
                 "metadata": metadata}, MODEL_PATH)
    META_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Saved {MODEL_PATH.relative_to(PROJECT_ROOT)} "
          f"({MODEL_PATH.stat().st_size / 1024:.0f} KB)")

    print("\n=== Reload test: loader on each test engine's full history ===")
    loaded = RulModel.load(MODEL_PATH)
    preds, flags = [], []
    for unit, hist in test_raw.groupby("unit"):
        out = loaded.predict_history(hist.reset_index(drop=True))
        preds.append(out["predicted_rul_cycles"])
        flags.append(out["short_history_warning"])
    preds = np.array(preds)
    y_true = rul_true.loc[sorted(test_raw["unit"].unique())].to_numpy()
    print(f"RMSE {rmse(y_true, preds):.2f} | MAE {mae(y_true, preds):.2f} | "
          f"NASA {nasa_score(y_true, preds):.0f}")
    print("(Compare with Phase 6b final: RMSE 18.23 | MAE 13.30 | NASA 582. "
          "Small differences are expected because the loader clips predictions "
          "at 0 and the model is retrained.)")
    print(f"Engines flagged short history (<30 cycles): {int(np.sum(flags))}")
    print(f"Predictions at the cap: {int(np.sum(preds >= CAP - 1))}/100")

    print("\n=== Input validation ===")
    one = test_raw[test_raw["unit"] == 1].reset_index(drop=True)
    for label, bad in {
        "missing column": one.drop(columns=["s_2"]),
        "two engines": test_raw[test_raw["unit"].isin([1, 2])].reset_index(drop=True),
        "unordered cycles": one.iloc[::-1].reset_index(drop=True),
    }.items():
        try:
            loaded.predict_history(bad)
            print(f"{label}: NOT rejected (unexpected)")
            return 1
        except ValueError as exc:
            print(f"{label}: rejected ({exc})")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, preds, s=18, alpha=0.7)
    lim = [0, max(y_true.max(), preds.max()) + 5]
    ax.plot(lim, lim, "k--", label="perfect")
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title("FD001 test engines: predicted vs true RUL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rul_pred_vs_true.png", dpi=120)
    plt.close(fig)
    print("\nSaved docs\\figures\\rul_pred_vs_true.png")
    print("RUL LOAD TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())