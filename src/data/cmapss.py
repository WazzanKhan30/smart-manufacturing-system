"""Loading and labelling for NASA C-MAPSS turbofan data (simulated)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.paths import CMAPSS_DIR

SETTING_COLUMNS = [f"op_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
ALL_COLUMNS = ["unit", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS  # 26 columns


def _read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")  # guard against trailing-space columns
    if df.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"{path.name}: expected {len(ALL_COLUMNS)} columns, found {df.shape[1]}"
        )
    df.columns = ALL_COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_train(subset: str = "FD001", data_dir: Path = CMAPSS_DIR) -> pd.DataFrame:
    """Run-to-failure training trajectories, with a 'RUL' column added."""
    df = _read_matrix(Path(data_dir) / f"train_{subset}.txt")
    df["RUL"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def load_test(subset: str = "FD001", data_dir: Path = CMAPSS_DIR) -> pd.DataFrame:
    """Test trajectories (truncated before failure). No RUL column."""
    return _read_matrix(Path(data_dir) / f"test_{subset}.txt")


def load_test_rul(subset: str = "FD001", data_dir: Path = CMAPSS_DIR) -> pd.Series:
    """True RUL after the last recorded cycle, indexed by test unit (1..N)."""
    s = pd.read_csv(Path(data_dir) / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0]
    s.index = range(1, len(s) + 1)
    s.name = "RUL_true"
    return s


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: its final recorded cycle (used for test scoring)."""
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].sort_values("unit").reset_index(drop=True)


def cap_rul(rul: pd.Series, cap: int) -> pd.Series:
    """Clip RUL at a maximum value (a modelling choice, compared in 6b)."""
    return rul.clip(upper=cap)