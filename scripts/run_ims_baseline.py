"""Phase 7a: IMS test 2 features, trend plots, Isolation Forest baseline.

Run from the project root with the virtual environment active:
    python scripts\\run_ims_baseline.py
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
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.data.ims import list_snapshots, load_snapshot, snapshot_time
from src.data.paths import DATA_PROCESSED, PROJECT_ROOT
from src.features.vibration import snapshot_features

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
FEATURES_CSV = DATA_PROCESSED / "ims_test2_features.csv"

TRAIN_N = 200      # first snapshots assumed healthy (my assumption, not tuned)
QUANTILE = 0.99    # alarm threshold = this quantile of training-window scores
RUN_LENGTH = 5     # consecutive snapshots above threshold to raise an alarm
SEED = 42


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def extract_features() -> pd.DataFrame:
    files = list_snapshots()
    print(f"Snapshot files found: {len(files)}")
    rows, bad = [], []
    t0 = time.perf_counter()
    for p in files:
        try:
            snap = load_snapshot(p)
        except ValueError as exc:
            bad.append(str(exc))
            continue
        rows.append({"time": snapshot_time(p), "file": p.name,
                     **snapshot_features(snap)})
    print(f"Extracted {len(rows)} snapshots in {time.perf_counter() - t0:.1f}s; "
          f"rejected {len(bad)}")
    for msg in bad[:10]:
        print(f"  REJECTED: {msg}")
    feats = pd.DataFrame(rows)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    feats.to_csv(FEATURES_CSV, index=False)
    return feats


def first_alarm(score: np.ndarray, thr: float) -> int | None:
    above = (score > thr).astype(int)
    run = np.convolve(above, np.ones(RUN_LENGTH, dtype=int), "valid") == RUN_LENGTH
    idx = np.where(run)[0]
    idx = idx[idx >= TRAIN_N]
    return int(idx[0] + RUN_LENGTH - 1) if len(idx) else None


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    section("Feature extraction (one file at a time)")
    feats = extract_features()
    n_feat = len([c for c in feats.columns if c.startswith("b")])
    print(f"Feature table: {feats.shape[0]} rows, {n_feat} features -> "
          f"{FEATURES_CSV.relative_to(PROJECT_ROOT)}")

    section("Timing checks")
    gaps = feats["time"].diff().dropna().dt.total_seconds() / 60
    print("Gap between snapshots (minutes), most common:")
    print(gaps.round(1).value_counts().head(5).to_string())
    print(f"First {feats['time'].iloc[0]}, last {feats['time'].iloc[-1]}")
    hours = (feats["time"] - feats["time"].iloc[0]).dt.total_seconds() / 3600

    section("Health indicators: first 50 vs last 50 snapshots (median)")
    rows = []
    for b in range(1, 5):
        for f in ("rms", "kurtosis"):
            col = f"b{b}_{f}"
            a, z = feats[col].iloc[:50].median(), feats[col].iloc[-50:].median()
            rows.append({"bearing": b, "feature": f, "first50": a, "last50": z,
                         "ratio": z / a if a else np.nan})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for b in range(1, 5):
        axes[0].plot(hours, feats[f"b{b}_rms"], lw=0.8, label=f"bearing {b}")
        axes[1].plot(hours, feats[f"b{b}_kurtosis"], lw=0.8, label=f"bearing {b}")
    axes[0].set_ylabel("RMS (sensor units)")
    axes[1].set_ylabel("Kurtosis (normal ~ 3)")
    axes[1].set_xlabel("Hours since start of test 2")
    axes[0].legend()
    axes[0].set_title("IMS test 2: health indicators (bearing 1 failed at the end)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ims_test2_trends.png", dpi=120)
    plt.close(fig)

    section(f"Isolation Forest per bearing (train on first {TRAIN_N} snapshots)")
    scores = pd.DataFrame({"hours": hours})
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    end_time = feats["time"].iloc[-1]
    for b in range(1, 5):
        cols = [c for c in feats.columns if c.startswith(f"b{b}_")]
        X = feats[cols].to_numpy()
        Xs = StandardScaler().fit(X[:TRAIN_N]).transform(X)
        iso = IsolationForest(n_estimators=200, random_state=SEED).fit(Xs[:TRAIN_N])
        s = -iso.score_samples(Xs)  # higher = more anomalous
        thr = float(np.quantile(s[:TRAIN_N], QUANTILE))
        alarm = first_alarm(s, thr)
        scores[f"bearing_{b}"] = s
        after = s[TRAIN_N:] > thr
        msg = "no alarm"
        if alarm is not None:
            h = (end_time - feats["time"].iloc[alarm]).total_seconds() / 3600
            msg = f"first alarm at snapshot {alarm}, {h:.1f} h before the end"
        print(f"bearing {b}: threshold {thr:.3f} | mean score train "
              f"{s[:TRAIN_N].mean():.3f}, last 50 {s[-50:].mean():.3f} | "
              f"{after.mean():.1%} of later snapshots above threshold | {msg}")
        ax = axes[b - 1]
        ax.plot(hours, s, lw=0.8)
        ax.axhline(thr, color="r", ls="--", lw=0.8)
        ax.axvspan(0, hours.iloc[TRAIN_N - 1], alpha=0.15, color="g")
        ax.set_ylabel(f"bearing {b}")
    axes[-1].set_xlabel("Hours since start (green = training window, red = threshold)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ims_test2_anomaly.png", dpi=120)
    plt.close(fig)
    scores.to_csv(RESULTS_DIR / "phase7a_anomaly_scores.csv", index=False)

    section("Saved")
    print("docs\\figures\\ims_test2_trends.png")
    print("docs\\figures\\ims_test2_anomaly.png")
    print("docs\\results\\phase7a_anomaly_scores.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())