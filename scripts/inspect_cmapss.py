"""Phase 6a: parse and sanity-check C-MAPSS FD001, plot sensor trends.

Run from the project root with the virtual environment active:
    python scripts\\inspect_cmapss.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.cmapss import (
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    last_cycle_rows,
    load_test,
    load_test_rul,
    load_train,
)
from src.data.paths import PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
SUBSET = "FD001"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def cycles_contiguous(df: pd.DataFrame) -> bool:
    """True if every engine's cycles are exactly 1..n with no gaps."""
    for _, g in df.groupby("unit"):
        if not np.array_equal(g["cycle"].to_numpy(), np.arange(1, len(g) + 1)):
            return False
    return True


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train, test, rul_true = load_train(SUBSET), load_test(SUBSET), load_test_rul(SUBSET)

    section("Shapes")
    print(f"train {train.shape}, test {test.shape}, RUL file rows {len(rul_true)}")
    print(f"train engines {train['unit'].nunique()}, test engines {test['unit'].nunique()}")

    section("Parse checks")
    print(f"Missing values: train {int(train.isna().sum().sum())}, "
          f"test {int(test.isna().sum().sum())}")
    print(f"Cycles contiguous 1..n per engine: train {cycles_contiguous(train)}, "
          f"test {cycles_contiguous(test)}")
    print(f"Test units match RUL rows: "
          f"{sorted(test['unit'].unique()) == list(rul_true.index)}")

    section("Engine lengths (cycles)")
    tr_len = train.groupby("unit")["cycle"].max()
    te_len = test.groupby("unit")["cycle"].max()
    desc = pd.DataFrame({"train_total_life": tr_len.describe(),
                         "test_recorded": te_len.describe()})
    print(desc.round(1).to_string())
    print(f"Test engines: last recorded cycle + true RUL (total life) -> "
          f"min {int((te_len + rul_true).min())}, max {int((te_len + rul_true).max())}")

    section("RUL label checks (train)")
    g = train.groupby("unit")["RUL"]
    print(f"Min RUL per engine always 0: {bool((g.min() == 0).all())}")
    print(f"Max RUL per engine equals length-1: "
          f"{bool((g.max() == tr_len - 1).all())}")
    print(f"Test true RUL: min {int(rul_true.min())}, median {rul_true.median():.0f}, "
          f"max {int(rul_true.max())}")

    section("Operating settings (FD001 should be near-constant)")
    print(train[SETTING_COLUMNS].describe().T[["mean", "std", "min", "max"]]
          .round(4).to_string())

    section("Sensors: spread, uniqueness, constant flag")
    stats = train[SENSOR_COLUMNS].agg(["mean", "std", "min", "max"]).T
    stats["n_unique"] = train[SENSOR_COLUMNS].nunique()
    stats["constant"] = stats["std"] < 1e-8
    print(stats.round(4).to_string())
    varying = [s for s in SENSOR_COLUMNS if not stats.loc[s, "constant"]]
    constant = [s for s in SENSOR_COLUMNS if stats.loc[s, "constant"]]
    print(f"\nVarying sensors ({len(varying)}): {varying}")
    print(f"Constant sensors ({len(constant)}): {constant}")

    section("Spearman correlation with RUL (descriptive, train, varying sensors)")
    corr = train[varying + ["RUL"]].corr(method="spearman")["RUL"].drop("RUL")
    print(corr.reindex(corr.abs().sort_values(ascending=False).index)
          .round(3).to_string())
    corr.rename("spearman_vs_rul").to_csv(RESULTS_DIR / "phase6a_sensor_rul_corr.csv")

    # Figure 1: engine lifetimes
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(tr_len, bins=20)
    ax.set_xlabel("Total life (cycles)")
    ax.set_ylabel("Number of training engines")
    ax.set_title(f"{SUBSET} training engine lifetimes")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmapss_lifetimes.png", dpi=120)
    plt.close(fig)

    # Figure 2: standardised sensor trends vs cycles-to-failure, 3 engines
    ncols = 4
    nrows = int(np.ceil(len(varying) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, s in zip(axes, varying):
        mu, sd = train[s].mean(), train[s].std()
        for u in (1, 2, 3):
            e = train[train["unit"] == u]
            ax.plot(e["RUL"], (e[s] - mu) / sd, lw=0.8, label=f"engine {u}")
        ax.set_title(s, fontsize=9)
        ax.invert_xaxis()
    for ax in axes[len(varying):]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.supxlabel("Cycles remaining until failure (time flows right)")
    fig.supylabel("Standardised sensor value")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cmapss_sensor_trends.png", dpi=110)
    plt.close(fig)

    section("Saved")
    print("docs\\figures\\cmapss_lifetimes.png")
    print("docs\\figures\\cmapss_sensor_trends.png")
    print("docs\\results\\phase6a_sensor_rul_corr.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())