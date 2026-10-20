"""Leak-free (past-only) feature construction for C-MAPSS RUL."""
from __future__ import annotations

import pandas as pd

from src.data.cmapss import SENSOR_COLUMNS, SETTING_COLUMNS

CONSTANT_SENSORS = ["s_1", "s_5", "s_10", "s_16", "s_18", "s_19"]
NEAR_USELESS = ["s_6"]
USED_SENSORS = [s for s in SENSOR_COLUMNS if s not in CONSTANT_SENSORS + NEAR_USELESS]

WINDOWS = (5, 15)
DIFF_LAG = 10


def build_features(
    df: pd.DataFrame, use_settings: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Return (df with features, feature column names).

    Every feature for row t is computed from that engine's cycles <= t only.
    """
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    base = USED_SENSORS + (SETTING_COLUMNS if use_settings else [])
    g = df.groupby("unit")

    parts = {}
    for w in WINDOWS:
        roll = g[USED_SENSORS].rolling(w, min_periods=1)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True).fillna(0.0)
        for s in USED_SENSORS:
            parts[f"{s}_mean{w}"] = mean[s]
            parts[f"{s}_std{w}"] = std[s]
    lagged = g[USED_SENSORS].shift(DIFF_LAG)
    for s in USED_SENSORS:
        parts[f"{s}_diff{DIFF_LAG}"] = (df[s] - lagged[s]).fillna(0.0)

    feats = pd.concat([df[base], pd.DataFrame(parts, index=df.index),
                       df[["cycle"]]], axis=1)
    return pd.concat([df, feats.drop(columns=[c for c in feats.columns
                                              if c in df.columns])], axis=1), \
        list(feats.columns)