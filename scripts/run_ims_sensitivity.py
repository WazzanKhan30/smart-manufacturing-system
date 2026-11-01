"""Phase 7b: alarm-timing sensitivity and common-mode analysis (IMS test 2).

Run from the project root with the virtual environment active:
    python scripts\\run_ims_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.data.paths import DATA_PROCESSED, PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
FEATURES_CSV = DATA_PROCESSED / "ims_test2_features.csv"

WINDOWS = (100, 200, 400)
QUANTILES = (0.95, 0.99, 0.999)
RUN_LENGTH = 5
SEED = 42
NYQUIST_HZ = 10_000.0  # 20 kHz sampling rate (readme)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def scores_for(X: np.ndarray, train_n: int) -> np.ndarray:
    Xs = StandardScaler().fit(X[:train_n]).transform(X)
    iso = IsolationForest(n_estimators=200, random_state=SEED).fit(Xs[:train_n])
    return -iso.score_samples(Xs)


def first_alarm(score: np.ndarray, thr: float, train_n: int) -> int | None:
    above = (score > thr).astype(int)
    run = np.convolve(above, np.ones(RUN_LENGTH, dtype=int), "valid") == RUN_LENGTH
    idx = np.where(run)[0]
    idx = idx[idx >= train_n]
    return int(idx[0] + RUN_LENGTH - 1) if len(idx) else None


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    feats = pd.read_csv(FEATURES_CSV, parse_dates=["time"])
    n = len(feats)
    end = feats["time"].iloc[-1]
    hours_before_end = (end - feats["time"]).dt.total_seconds() / 3600
    print(f"Loaded {n} snapshots from {FEATURES_CSV.relative_to(PROJECT_ROOT)}")

    section("Sensitivity: first alarm, hours before the end (blank = no alarm)")
    rows = []
    all_scores = {}
    for b in range(1, 5):
        cols = [c for c in feats.columns if c.startswith(f"b{b}_")]
        X = feats[cols].to_numpy()
        for train_n in WINDOWS:
            s = scores_for(X, train_n)
            all_scores[(b, train_n)] = s
            for q in QUANTILES:
                thr = float(np.quantile(s[:train_n], q))
                a = first_alarm(s, thr, train_n)
                rows.append({
                    "bearing": b, "train_n": train_n, "quantile": q,
                    "first_alarm_h_before_end":
                        None if a is None else round(float(hours_before_end.iloc[a]), 1),
                    "frac_later_above": float((s[train_n:] > thr).mean()),
                })
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "phase7b_sensitivity.csv", index=False)
    pivot = res.pivot_table(index=["bearing", "train_n"], columns="quantile",
                            values="first_alarm_h_before_end", dropna=False)
    print(pivot.to_string(na_rep="none"))

    section("Spread of first-alarm time across the 9 settings (per bearing)")
    for b in range(1, 5):
        v = res[res["bearing"] == b]["first_alarm_h_before_end"].dropna()
        missing = 9 - len(v)
        if len(v):
            print(f"bearing {b}: min {v.min():.1f} h, median {v.median():.1f} h, "
                  f"max {v.max():.1f} h before end; no alarm in {missing}/9 settings")
        else:
            print(f"bearing {b}: no alarm in any setting")

    section("Common-mode drift (window 200): bearing vs median of the other three")
    base = {b: all_scores[(b, 200)] for b in range(1, 5)}
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    hours = (feats["time"] - feats["time"].iloc[0]).dt.total_seconds() / 3600
    summary = []
    for b in range(1, 5):
        others = np.median([base[o] for o in range(1, 5) if o != b], axis=0)
        diff = base[b] - others
        summary.append({
            "bearing": b,
            "own_last50": base[b][-50:].mean(),
            "others_median_last50": others[-50:].mean(),
            "diff_last50": diff[-50:].mean(),
            "diff_train_mean": diff[:200].mean(),
        })
        ax = axes[b - 1]
        ax.plot(hours, base[b], lw=0.8, label=f"bearing {b}")
        ax.plot(hours, others, lw=0.8, label="median of the other three")
        ax.set_ylabel(f"bearing {b}")
        ax.legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("Hours since start of test 2")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ims_test2_common_mode.png", dpi=120)
    plt.close(fig)
    print(pd.DataFrame(summary).round(3).to_string(index=False))

    section("Band-power shift (last 50 vs first 50 snapshots), in Hz")
    for b in range(1, 5):
        d = {}
        for i in range(1, 9):
            col = f"b{b}_band{i}_ratio"
            d[f"band{i} ({(i - 1) * NYQUIST_HZ / 8:.0f}-{i * NYQUIST_HZ / 8:.0f} Hz)"] = (
                feats[col].iloc[-50:].median() - feats[col].iloc[:50].median())
        print(f"bearing {b}: " + ", ".join(f"{k}: {v:+.3f}" for k, v in d.items()))
    for b in range(1, 5):
        c0 = feats[f"b{b}_centroid_nyq"].iloc[:50].median() * NYQUIST_HZ
        c1 = feats[f"b{b}_centroid_nyq"].iloc[-50:].median() * NYQUIST_HZ
        print(f"bearing {b} spectral centroid: {c0:.0f} Hz -> {c1:.0f} Hz")

    section("Saved")
    print("docs\\results\\phase7b_sensitivity.csv")
    print("docs\\figures\\ims_test2_common_mode.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())