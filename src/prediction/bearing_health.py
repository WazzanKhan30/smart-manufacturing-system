"""Envelope-based bearing fault indicator for IMS-style snapshots.

Designed on ONE run (IMS test 2, bearing 1 outer-race failure). Window,
threshold and band choice were fixed after looking at that run.
"""
from __future__ import annotations

import numpy as np

from src.features.envelope import N_SAMPLES, envelope_spectrum, peak_ratio

ALL_BANDS = [(500, 2000), (2000, 5000), (5000, 9000)]
VOTING_BANDS = [(2000, 5000), (5000, 9000)]  # 500-2000 Hz rose on all bearings

LIMITS = (
    "Prototype designed on a single run of one lab rig (IMS test 2). Window, "
    "threshold and voting bands were chosen after seeing that run. Not validated "
    "on other machines or other failures. Decision support only."
)


def band_key(band: tuple[int, int]) -> str:
    return f"{band[0]}-{band[1]}"


def is_flagged(ratios: dict, threshold: float) -> bool:
    """True when every voting band exceeds the threshold."""
    return all(ratios[band_key(b)] > threshold for b in VOTING_BANDS)


class BearingHealthScorer:
    """Stateful scorer: keeps a streak of consecutive flagged snapshots."""

    def __init__(self, window_hz=(225.0, 240.0), threshold: float = 10.0,
                 run_length: int = 5, n_channels: int = 4):
        self.window_hz = window_hz
        self.threshold = threshold
        self.run_length = run_length
        self.n_channels = n_channels
        self.reset()

    def reset(self) -> None:
        self._streak = [0] * self.n_channels

    def snapshot_streaks(self) -> list[int]:
        return self._streak.copy()

    def restore_streaks(self, streaks: list[int]) -> None:
        if len(streaks) != self.n_channels:
            raise ValueError(f"expected {self.n_channels} streak counters")
        if any(
            not isinstance(streak, int) or isinstance(streak, bool) or streak < 0
            for streak in streaks
        ):
            raise ValueError("streak counters must be non-negative integers")
        self._streak = streaks.copy()

    def update_status(self, channel: int, flagged: bool) -> str:
        """Update the streak for one channel and return its status."""
        self._streak[channel] = self._streak[channel] + 1 if flagged else 0
        if self._streak[channel] >= self.run_length:
            return "alarm"
        return "watch" if flagged else "normal"

    def _validate(self, snapshot: np.ndarray) -> np.ndarray:
        snap = np.asarray(snapshot, dtype=float)
        if snap.shape != (N_SAMPLES, self.n_channels):
            raise ValueError(f"expected shape {(N_SAMPLES, self.n_channels)}, "
                             f"got {snap.shape}")
        if not np.isfinite(snap).all():
            raise ValueError("snapshot contains NaN or inf")
        return snap

    def score_snapshot(self, snapshot: np.ndarray) -> dict:
        snap = self._validate(snapshot)
        bearings = []
        for ch in range(self.n_channels):
            ratios = {band_key(b): peak_ratio(envelope_spectrum(snap[:, ch], b),
                                              *self.window_hz) for b in ALL_BANDS}
            flagged = is_flagged(ratios, self.threshold)
            bearings.append({
                "bearing": ch + 1,
                "ratios": ratios,
                "flagged": flagged,
                "status": self.update_status(ch, flagged),
                "streak": self._streak[ch],
            })
        return {"bearings": bearings, "limits": LIMITS}