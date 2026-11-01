"""Phase 7c, step 2: raw spectrum of bearing 1, early vs late snapshot.

Run from the project root with the virtual environment active:
    python scripts\\plot_ims_spectrum.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.ims import list_snapshots, load_snapshot
from src.data.paths import PROJECT_ROOT

FS = 20_000.0  # sampling rate in Hz (readme)
BPFO = 236.0   # outer-race fault frequency in Hz (papers, see data_sources.md)
FIG = PROJECT_ROOT / "docs" / "figures" / "ims_bearing1_spectrum.png"


def spectrum(x: np.ndarray):
    xc = x - x.mean()
    mag = np.abs(np.fft.rfft(xc * np.hanning(len(xc)))) / len(xc)
    freqs = np.fft.rfftfreq(len(xc), d=1 / FS)
    return freqs, mag


def main() -> int:
    files = list_snapshots()
    picks = {"early (snapshot 10)": files[10], "late (snapshot 980)": files[980]}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, (label, path) in zip(axes, picks.items()):
        f, m = spectrum(load_snapshot(path)[:, 0])  # channel 1 = bearing 1
        ax.plot(f, m, lw=0.6)
        for k in (1, 2, 3):
            ax.axvline(k * BPFO, color="r", ls="--", lw=0.6)
        ax.set_xlim(0, 1500)
        ax.set_ylabel("Amplitude")
        ax.set_title(f"Bearing 1, {label}: {path.name}", fontsize=9)
        band = (f > 200) & (f < 280)
        print(f"{label}: strongest peak 200-280 Hz at {f[band][np.argmax(m[band])]:.1f} Hz, "
              f"amplitude {m[band].max():.5f}; median amplitude 0-1500 Hz "
              f"{np.median(m[f < 1500]):.5f}")
    axes[-1].set_xlabel("Frequency (Hz); red dashed lines = 1x, 2x, 3x BPFO (236 Hz)")
    fig.tight_layout()
    fig.savefig(FIG, dpi=120)
    plt.close(fig)
    print(f"Saved {FIG.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())