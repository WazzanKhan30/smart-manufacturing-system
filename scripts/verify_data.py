"""Phase 2: verify that the AI4I 2020 CSV is present and readable.

Run from the project root with the virtual environment active:
    python scripts\\verify_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow "from src..." imports when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.paths import AI4I_CSV

EXPECTED_ROWS = 10_000  # stated on the UCI dataset page


def main() -> int:
    print(f"Looking for: {AI4I_CSV}")
    if not AI4I_CSV.exists():
        print("MISSING - copy the CSV to data\\raw\\ai4i2020.csv (see Phase 2, Step 5)")
        return 1

    size_kb = AI4I_CSV.stat().st_size / 1024
    print(f"Found file, size: {size_kb:.1f} KB")

    df = pd.read_csv(AI4I_CSV)
    print(f"Rows: {len(df)}   Columns: {df.shape[1]}")
    print("Column names:")
    for name in df.columns:
        print(f"  - {name!r}")

    if len(df) != EXPECTED_ROWS:
        print(f"WARNING: expected {EXPECTED_ROWS} rows, found {len(df)}")
        return 1

    print("\nDATA CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())