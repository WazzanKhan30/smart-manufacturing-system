"""Phase 7c, step 4: envelope peak ratio over time, all bearings, all bands.

Run from the project root with the virtual environment active:
    python scripts\\run_ims_envelope_trend.py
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

from src.data.ims import list_snapshots, load_snapshot, snapshot_time
from src.data.paths import DATA_PROCESSED, PROJECT_ROOT
from src.features.envelope import BANDS, envelope_spectrum, peak_ratio

WINDOW_HZ = (225.0, 240.0)  # chosen after seeing the bearing-1 peak at ~231 Hz
THRESHOLD = 10.0            # my choice, see notes
RUN_LENGTH = 5
OUT_CSV = DATA_PROCESSED / "ims_test2_envelope_ratio.csv"
FIG = PROJECT_ROOT / "docs" / "figures" / "ims_test2_envelope_trend.png"


def first_alarm(r: np.ndarray) -> int | None:
    above = (r > THRESHOLD).astype(int)
    run = np.convolve(above, np.ones(RUN_LENGTH, dtype=int), "valid") == RUN_LENGTH
    idx = np.where(run)[0]
    return int(idx[0] + RUN_LENGTH - 1) if len(idx) else None


def main() -> int:
    files = list_snapshots()
    rows = []
    t0 = time.perf_counter()
    for i, p in enumerate(files):
        snap = load_snapshot(p)
        row = {"time": snapshot_time(p)}
        for ch in range(4):
            for band in BANDS:
                mag = envelope_spectrum(snap[:, ch], band)
                row[f"b{ch + 1}_{band[0]}_{band[1]}"] = peak_ratio(mag, *WINDOW_HZ)
        rows.append(row)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(files)} snapshots, {time.perf_counter() - t0:.0f}s")
    df = pd.DataFrame(rows)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Done in {time.perf_counter() - t0:.0f}s -> {OUT_CSV.relative_to(PROJECT_ROOT)}")

    end = df["time"].iloc[-1]
    hours = (df["time"] - df["time"].iloc[0]).dt.total_seconds() / 3600
    print(f"\nThreshold {THRESHOLD}, {RUN_LENGTH} consecutive snapshots, "
          f"window {WINDOW_HZ[0]:.0f}-{WINDOW_HZ[1]:.0f} Hz")
    print(f"{'bearing':<8}{'band (Hz)':<12}{'median first50':>15}{'median last50':>15}"
          f"{'%>thr':>8}  first alarm")
    for b in range(1, 5):
        for band in BANDS:
            r = df[f"b{b}_{band[0]}_{band[1]}"].to_numpy()
            a = first_alarm(r)
            msg = "none" if a is None else f"{(end - df['time'].iloc[a]).total_seconds() / 3600:.1f} h before end"
            print(f"{b:<8}{band[0]}-{band[1]:<7}{np.median(r[:50]):>15.1f}"
                  f"{np.median(r[-50:]):>15.1f}{(r > THRESHOLD).mean() * 100:>7.1f}%  {msg}")

    fig, axes = plt.subplots(len(BANDS), 1, figsize=(10, 9), sharex=True)
    for ax, band in zip(axes, BANDS):
        for b in range(1, 5):
            ax.plot(hours, df[f"b{b}_{band[0]}_{band[1]}"], lw=0.7, label=f"bearing {b}")
        ax.axhline(THRESHOLD, color="k", ls="--", lw=0.6)
        ax.set_yscale("log")
        ax.set_ylabel(f"ratio, {band[0]}-{band[1]} Hz")
    axes[0].legend(fontsize=7, ncol=4)
    axes[-1].set_xlabel("Hours since start of test 2 (dashed = threshold)")
    fig.tight_layout()
    fig.savefig(FIG, dpi=120)
    plt.close(fig)
    print(f"Saved {FIG.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())