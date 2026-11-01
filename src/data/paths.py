"""Central place for project paths, so no other file hardcodes them."""
from __future__ import annotations

from pathlib import Path

# paths.py is at <root>/src/data/paths.py, so the root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

AI4I_CSV = DATA_RAW / "ai4i2020.csv"
CMAPSS_DIR = DATA_RAW / "cmapss"
IMS_DIR = DATA_RAW / "ims"
IMS_TEST2_DIR = IMS_DIR / "2nd_test"