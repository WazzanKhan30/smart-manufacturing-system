"""Envelope-spectrum features for bearing fault detection (IMS, 20 kHz)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

FS = 20_000.0
N_SAMPLES = 20_480
BANDS = [(500, 2000), (2000, 5000), (5000, 9000)]  # Hz, untuned choices
FREQS = np.fft.rfftfreq(N_SAMPLES, d=1 / FS)
_SOS = {b: butter(4, [b[0], b[1]], btype="bandpass", fs=FS, output="sos") for b in BANDS}
_HANN = np.hanning(N_SAMPLES)
_REF = (FREQS > 10) & (FREQS < 600)


def envelope_spectrum(x: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    """Magnitude spectrum of the Hilbert envelope of the band-passed signal."""
    if len(x) != N_SAMPLES:
        raise ValueError(f"expected {N_SAMPLES} samples, got {len(x)}")
    env = np.abs(hilbert(sosfiltfilt(_SOS[band], x - x.mean())))
    env = env - env.mean()
    return np.abs(np.fft.rfft(env * _HANN)) / N_SAMPLES


def peak_ratio(mag: np.ndarray, lo: float, hi: float) -> float:
    """Largest value in [lo, hi] Hz divided by the median over 10-600 Hz."""
    win = (FREQS >= lo) & (FREQS <= hi)
    return float(mag[win].max() / np.median(mag[_REF]))