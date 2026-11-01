"""Phase 7c, step 6: test the bearing-health scorer.

Run from the project root with the virtual environment active:
    python scripts\\test_bearing_scorer.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.ims import list_snapshots, load_snapshot
from src.data.paths import DATA_PROCESSED
from src.prediction.bearing_health import (
    ALL_BANDS, VOTING_BANDS, BearingHealthScorer, band_key, is_flagged,
)

RATIO_CSV = DATA_PROCESSED / "ims_test2_envelope_ratio.csv"


def main() -> int:
    files = list_snapshots()

    print("=== Single snapshots (fresh scorer each time) ===")
    for idx in (10, 500, 980):
        out = BearingHealthScorer().score_snapshot(load_snapshot(files[idx]))
        print(f"snapshot {idx} ({files[idx].name}):")
        for b in out["bearings"]:
            r = ", ".join(f"{k}: {v:.1f}" for k, v in b["ratios"].items())
            print(f"  bearing {b['bearing']}: {b['status']:<6} flagged={b['flagged']}  "
                  f"ratios [{r}]")

    print("\n=== Input validation ===")
    scorer = BearingHealthScorer()
    snap = load_snapshot(files[10])
    bad_nan = snap.copy()
    bad_nan[0, 0] = np.nan
    for label, bad in {"wrong shape": snap[:1000], "NaN value": bad_nan}.items():
        try:
            scorer.score_snapshot(bad)
            print(f"{label}: NOT rejected (unexpected)")
            return 1
        except ValueError as exc:
            print(f"{label}: rejected ({exc})")

    print("\n=== Latency: score_snapshot on one snapshot, 4 bearings x 3 bands ===")
    s = BearingHealthScorer()
    for _ in range(3):
        s.score_snapshot(snap)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        s.score_snapshot(snap)
        times.append((time.perf_counter() - t0) * 1000)
    print(f"median {np.median(times):.0f} ms, p95 {np.percentile(times, 95):.0f} ms "
          f"(single laptop)")

    print("\n=== Replay of the combined rule over all 984 snapshots (from saved ratios) ===")
    df = pd.read_csv(RATIO_CSV, parse_dates=["time"])
    end = df["time"].iloc[-1]
    replay = BearingHealthScorer()
    first = {b: None for b in range(1, 5)}
    flagged_counts = {b: 0 for b in range(1, 5)}
    for i, row in df.iterrows():
        for b in range(1, 5):
            ratios = {band_key(bd): row[f"b{b}_{bd[0]}_{bd[1]}"] for bd in ALL_BANDS}
            f = is_flagged(ratios, replay.threshold)
            flagged_counts[b] += int(f)
            if replay.update_status(b - 1, f) == "alarm" and first[b] is None:
                first[b] = i
    for b in range(1, 5):
        msg = "no alarm" if first[b] is None else (
            f"first alarm {(end - df['time'].iloc[first[b]]).total_seconds() / 3600:.1f} "
            f"h before end")
        print(f"bearing {b}: {flagged_counts[b]}/{len(df)} snapshots flagged, {msg}")
    print("voting bands:", [band_key(b) for b in VOTING_BANDS])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())