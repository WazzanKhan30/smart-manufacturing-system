"""Phase 3: exploratory data analysis for AI4I 2020.

Run from the project root with the virtual environment active:
    python scripts\\run_eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.loader import (
    FAILURE_MODE_COLUMNS,
    SENSOR_COLUMNS,
    TARGET_COLUMN,
    load_ai4i,
)
from src.data.paths import PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "docs" / "figures"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ai4i()

    section("Shape and dtypes")
    print(df.shape)
    print(df.dtypes.to_string())

    section("Missing values per column")
    print(df.isna().sum().to_string())

    section("Duplicates")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Duplicate UDI: {df['UDI'].duplicated().sum()}")
    print(f"Duplicate Product ID: {df['Product ID'].duplicated().sum()}")

    section("Target distribution")
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    print(counts.to_string())
    print(f"Failure rate: {df[TARGET_COLUMN].mean():.4%}")

    section("Failure-mode counts")
    print(df[FAILURE_MODE_COLUMNS].sum().to_string())

    section("Leakage check: is Machine failure defined by the five modes?")
    any_mode = (df[FAILURE_MODE_COLUMNS].sum(axis=1) > 0).astype(int)
    print(pd.crosstab(df[TARGET_COLUMN], any_mode,
                      rownames=["Machine failure"], colnames=["any mode = 1"]))
    mismatch = (df[TARGET_COLUMN] != any_mode).sum()
    print(f"Rows where target != any(mode): {mismatch}")
    print("Failure rows with NO mode flagged:")
    print(df[(df[TARGET_COLUMN] == 1) & (any_mode == 0)]
          [["UDI", "Type"] + FAILURE_MODE_COLUMNS].to_string())

    section("Failure rate by product Type")
    print(df.groupby("Type")[TARGET_COLUMN].agg(["count", "mean"]).to_string())

    section("Sensor summary statistics")
    print(df[SENSOR_COLUMNS].describe().T.to_string())

    # Figure 1: sensor distributions split by failure
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), SENSOR_COLUMNS):
        sns.histplot(data=df, x=col, hue=TARGET_COLUMN, bins=40,
                     stat="density", common_norm=False, ax=ax)
        ax.set_title(col)
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sensor_distributions.png", dpi=120)
    plt.close(fig)

    # Figure 2: correlation heatmap of sensors + target
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[SENSOR_COLUMNS + [TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation (sensors and target)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correlation_heatmap.png", dpi=120)
    plt.close(fig)

    # Figure 3: target balance
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.countplot(data=df, x=TARGET_COLUMN, ax=ax)
    ax.set_title("Machine failure counts")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_balance.png", dpi=120)
    plt.close(fig)

    section("Saved figures")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(p.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())