"""Time- and frequency-domain features for one vibration channel."""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

N_BANDS = 8


def time_features(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "rms": rms,
        "peak": peak,
        "p2p": float(x.max() - x.min()),
        "kurtosis": float(kurtosis(x, fisher=False)),  # normal signal ~ 3
        "skew": float(skew(x)),
        "crest": peak / rms if rms > 0 else 0.0,
    }


def freq_features(x: np.ndarray) -> dict:
    """Band power fractions and centroid, as fractions of the Nyquist frequency.

    Independent of the sampling rate: band i covers [(i-1)/8, i/8] of Nyquist.
    """
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    power = np.abs(np.fft.rfft(xc * np.hanning(len(xc)))) ** 2
    power = power[1:]  # drop the DC bin
    total = power.sum()
    out = {}
    if total <= 0:
        out.update({f"band{i + 1}_ratio": 0.0 for i in range(N_BANDS)})
        out["centroid_nyq"] = 0.0
        return out
    for i, band in enumerate(np.array_split(power, N_BANDS)):
        out[f"band{i + 1}_ratio"] = float(band.sum() / total)
    freqs = np.arange(1, len(power) + 1) / len(power)  # fraction of Nyquist
    out["centroid_nyq"] = float((freqs * power).sum() / total)
    return out


def snapshot_features(snapshot: np.ndarray) -> dict:
    """Features for all channels: keys look like 'b1_rms', 'b3_band4_ratio'."""
    feats = {}
    for ch in range(snapshot.shape[1]):
        x = snapshot[:, ch]
        for name, value in {**time_features(x), **freq_features(x)}.items():
            feats[f"b{ch + 1}_{name}"] = value
    return feats