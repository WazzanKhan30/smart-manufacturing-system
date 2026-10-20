"""Phase 6b: RUL features, grouped CV, cap comparison, test evaluation.

Run from the project root with the virtual environment active:
    python scripts\\train_rul.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

from src.data.cmapss import cap_rul, last_cycle_rows, load_test, load_test_rul, load_train
from src.data.paths import PROJECT_ROOT
from src.features.rul_features import build_features
from src.training.rul_eval import mae, nasa_score, rmse

RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
SEED = 42
CAPS = [None, 125, 150]
N_CUTS = 5  # random truncation points per validation engine


def make_model() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=15,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, n_jobs=2, random_state=SEED, verbose=-1,
    )


def truncation_rows(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Pick N_CUTS random rows per engine, mimicking test truncation.

    Cuts are limited to cycles 30..(life-7) so the true RUL (life - cycle)
    falls roughly in the 7..145+ range seen in the test set.
    """
    picks = []
    for _, g in df.groupby("unit"):
        life = int(g["cycle"].max())
        lo, hi = 30, max(31, life - 7)
        cycles = rng.integers(lo, hi + 1, size=N_CUTS)
        picks.append(g[g["cycle"].isin(cycles)])
    return pd.concat(picks)


def cv_score(train, feat_cols, cap, use_cols=None) -> dict:
    cols = use_cols or feat_cols
    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(SEED)
    y_all, p_all = [], []
    for tr_idx, va_idx in gkf.split(train, groups=train["unit"]):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        y_tr = cap_rul(tr["RUL"], cap) if cap else tr["RUL"]
        model = make_model().fit(tr[cols], y_tr)
        va_cut = truncation_rows(va, rng)
        y_all.append(va_cut["RUL"].to_numpy())
        p_all.append(model.predict(va_cut[cols]))
    y, p = np.concatenate(y_all), np.concatenate(p_all)
    # Evaluate against the capped truth only for the cap's own training target,
    # but ALWAYS report against the uncapped true RUL (comparable across caps).
    return {"rmse": rmse(y, p), "mae": mae(y, p), "nasa": nasa_score(y, p)}


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_raw, test_raw = load_train(), load_test()
    rul_true = load_test_rul()

    train, feat_cols = build_features(train_raw, use_settings=False)
    train_s, feat_cols_s = build_features(train_raw, use_settings=True)
    test, _ = build_features(test_raw, use_settings=False)
    print(f"Feature count (no settings): {len(feat_cols)}; "
          f"with settings: {len(feat_cols_s)}")

    print("\n=== Leakage guard: features for cycle t ignore cycles > t ===")
    e = train_raw[train_raw["unit"] == 1]
    cut = e[e["cycle"] <= 80]
    f_full, _ = build_features(e)
    f_cut, _ = build_features(cut)
    probe = [c for c in feat_cols if c != "cycle"]
    same = np.allclose(f_full.loc[f_full["cycle"] <= 80, probe].to_numpy(),
                       f_cut[probe].to_numpy())
    print(f"Features at cycles 1..80 identical when future rows are removed: {same}")
    if not same:
        print("LEAKAGE DETECTED - stopping")
        return 1

    section_rows = []

    print("\n=== Baselines on grouped CV (truncated windows, uncapped truth) ===")
    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(SEED)
    y_all, p_all = [], []
    for tr_idx, va_idx in gkf.split(train, groups=train["unit"]):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        cut_rows = truncation_rows(va, rng)
        y_all.append(cut_rows["RUL"].to_numpy())
        p_all.append(np.full(len(cut_rows), tr["RUL"].mean()))
    y, p = np.concatenate(y_all), np.concatenate(p_all)
    base = {"model": "mean-RUL baseline", "rmse": rmse(y, p), "mae": mae(y, p),
            "nasa": nasa_score(y, p)}
    print(pd.Series(base).to_string())
    section_rows.append(base)

    cycle_only = cv_score(train, feat_cols, None, use_cols=["cycle"])
    print(f"\ncycle-number-only LightGBM: {cycle_only}")
    section_rows.append({"model": "cycle-only", **cycle_only})

    print("\n=== Cap comparison (feature set: no settings) ===")
    for cap in CAPS:
        t0 = time.perf_counter()
        r = cv_score(train, feat_cols, cap)
        print(f"cap={cap}: RMSE {r['rmse']:.2f}  MAE {r['mae']:.2f}  "
              f"NASA {r['nasa']:.0f}  ({time.perf_counter() - t0:.1f}s)")
        section_rows.append({"model": f"lgbm cap={cap}", **r})

    print("\n=== Do the settings help? (same cap sweep, with settings) ===")
    for cap in CAPS:
        r = cv_score(train_s, feat_cols_s, cap)
        print(f"cap={cap} +settings: RMSE {r['rmse']:.2f}  MAE {r['mae']:.2f}  "
              f"NASA {r['nasa']:.0f}")
        section_rows.append({"model": f"lgbm cap={cap} +settings", **r})

    pd.DataFrame(section_rows).to_csv(RESULTS_DIR / "phase6b_cv.csv", index=False)

    # Choose the cap by lowest CV RMSE among the no-settings runs (rule fixed here).
    cv = {r["model"]: r for r in section_rows if r["model"].startswith("lgbm cap=")
          and "+settings" not in r["model"]}
    best_name = min(cv, key=lambda k: cv[k]["rmse"])
    best_cap = None if best_name.endswith("None") else int(best_name.split("=")[1])
    print(f"\nChosen cap (lowest CV RMSE, no settings): {best_cap}")

    print("\n=== Final model on all training engines, scored on the 100 test engines ===")
    y_fit = cap_rul(train["RUL"], best_cap) if best_cap else train["RUL"]
    final = make_model().fit(train[feat_cols], y_fit)
    test_last = last_cycle_rows(test)
    pred = final.predict(test_last[feat_cols])
    y_true = rul_true.loc[test_last["unit"]].to_numpy()
    print(f"RMSE {rmse(y_true, pred):.2f} | MAE {mae(y_true, pred):.2f} | "
          f"NASA score {nasa_score(y_true, pred):.0f}")
    d = pred - y_true
    print(f"Late predictions (pred > true): {(d > 0).sum()}/100; "
          f"mean error {d.mean():+.2f}")

    mean_pred = np.full(len(y_true), train["RUL"].mean())
    print(f"Mean-RUL baseline on test: RMSE {rmse(y_true, mean_pred):.2f} | "
          f"MAE {mae(y_true, mean_pred):.2f}")

    # Bootstrap over test engines
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(y_true), len(y_true))
        boots.append(rmse(y_true[i], pred[i]))
    print(f"RMSE 95% bootstrap interval over engines: "
          f"{np.percentile(boots, 2.5):.2f} to {np.percentile(boots, 97.5):.2f}")

    pd.DataFrame({"unit": test_last["unit"], "true_RUL": y_true,
                  "pred_RUL": pred}).to_csv(
        RESULTS_DIR / "phase6b_test_predictions.csv", index=False)
    print("\nSaved docs\\results\\phase6b_cv.csv and phase6b_test_predictions.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())