"""Loading IMS bearing snapshots (real lab run-to-failure data, test 2)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import IMS_TEST2_DIR

N_SAMPLES = 20480  # rows per snapshot (observed in the first test-2 file)
N_CHANNELS = 4  # Bearing k = channel k (readme, set 2)
FILENAME_FORMAT = "%Y.%m.%d.%H.%M.%S"


def snapshot_time(path: Path) -> datetime:
    return datetime.strptime(Path(path).name, FILENAME_FORMAT)


def list_snapshots(data_dir: Path = IMS_TEST2_DIR) -> list[Path]:
    """All snapshot files, sorted by the timestamp in the file name."""
    files = [p for p in Path(data_dir).iterdir() if p.is_file()]
    try:
        files.sort(key=snapshot_time)
    except ValueError as exc:
        raise ValueError(f"Unexpected file name in {data_dir}: {exc}") from exc
    return files


def load_snapshot(path: Path) -> np.ndarray:
    """Read one snapshot as an array of shape (N_SAMPLES, N_CHANNELS)."""
    arr = pd.read_csv(path, sep=r"\s+", header=None, dtype=float).to_numpy()
    if arr.shape != (N_SAMPLES, N_CHANNELS):
        raise ValueError(f"{Path(path).name}: shape {arr.shape}, "
                         f"expected {(N_SAMPLES, N_CHANNELS)}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{Path(path).name}: contains NaN or inf")
    return arr