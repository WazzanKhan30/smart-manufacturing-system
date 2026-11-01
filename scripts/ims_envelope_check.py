"""Phase 7c, step 3: envelope spectrum of bearing 1, early vs late snapshot.

Run from the project root with the virtual environment active:
    python scripts\\ims_envelope_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from src.data.ims import list_snapshots, load_snapshot
from src.data.paths import PROJECT_ROOT

FS = 20_000.0
BPFO = 236.0
BANDS = [(500, 2000), (2000, 5000), (5000, 9000)]  # Hz, my choices, untuned
SEARCH = (225.0, 245.0)  # Hz window around BPFO (observed raw peak was 231 Hz)
FIG = PROJECT_ROOT / "docs" / "figures" / "ims_bearing1_envelope.png"


def envelope_spectrum(x: np.ndarray, lo: float, hi: float):
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env * np.hanning(len(env)))) / len(env)
    return np.fft.rfftfreq(len(env), d=1 / FS), mag


def main() -> int:
    files = list_snapshots()
    picks = {"early (snapshot 10)": files[10], "late (snapshot 980)": files[980]}
    fig, axes = plt.subplots(len(BANDS), 2, figsize=(12, 8), sharex=True)
    for col, (label, path) in enumerate(picks.items()):
        x = load_snapshot(path)[:, 0]
        for row, (lo, hi) in enumerate(BANDS):
            f, m = envelope_spectrum(x, lo, hi)
            ref = (f > 10) & (f < 600)
            win = (f >= SEARCH[0]) & (f <= SEARCH[1])
            pk_f, pk = f[win][np.argmax(m[win])], m[win].max()
            ratio = pk / np.median(m[ref])
            print(f"{label} band {lo}-{hi} Hz: peak {pk_f:.1f} Hz, "
                  f"amplitude {pk:.5f}, ratio to median(10-600 Hz) {ratio:.1f}")
            ax = axes[row, col]
            ax.plot(f, m, lw=0.6)
            for k in (1, 2, 3):
                ax.axvline(k * BPFO, color="r", ls="--", lw=0.6)
            ax.set_xlim(0, 800)
            ax.set_title(f"{label}, band {lo}-{hi} Hz", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Envelope frequency (Hz); red = 1x, 2x, 3x BPFO")
    fig.tight_layout()
    fig.savefig(FIG, dpi=120)
    plt.close(fig)
    print(f"Saved {FIG.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())