"""Run and plot the Sardoba seepage and settlement follow-up."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sardoba_forecast import run as forecast
from sardoba_seepage import run as seepage


def summary(out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for name, ax in zip(("absolute", "shore_relative"), axes[0]):
        scores = pd.read_csv(out / (name + "_scores.csv")).set_index("method")
        chosen = scores.index[0]
        ids = list(dict.fromkeys([chosen, "persistence", "exponential"]))
        measures = scores.loc[ids]
        positions = np.arange(len(ids))
        ax.bar(
            positions - 0.18,
            measures.validation_rmse,
            0.36,
            color="#7095aa",
            label="Pre-event validation",
        )
        ax.bar(positions + 0.18, measures.holdout_rmse, 0.36, color="#174b67", label="May–Dec 2020")
        ax.set(
            xticks=positions,
            xticklabels=[x.replace("_", "\n") for x in ids],
            title={
                "absolute": "Absolute settlement | common SBAS inversion",
                "shore_relative": "Shore-relative settlement | cutoff-specific fits",
            }[name],
            ylabel="RMSE (mm)",
        )
        ax.legend(frameon=False, fontsize=9)
    fs = pd.read_csv(out / "fem_stability.csv", parse_dates=["date"])
    fine = fs[fs.case == "2.5m_0.5d_K0.12_F1"]
    for side, group in fine.groupby("slope"):
        axes[1, 0].plot(group.date, group.FS, ".-", label=side)
    axes[1, 0].set(title="2D Richards FEM and Bishop | nominal scenario", ylabel="Factor of safety")
    axes[1, 0].legend(frameon=False)
    last = fs[(fs.date == fs.date.max()) & (fs.mesh_m == 2.5) & (fs.dt_days == 1)]
    for i, (side, group) in enumerate(last.groupby("slope")):
        positions = np.arange(len(group))
        axes[1, 1].barh(positions + 0.34 * i, group.FS, 0.32, label=side)
    axes[1, 1].set(
        title="High-pool sensitivity",
        xlabel="Factor of safety",
        yticks=positions + 0.17,
        yticklabels=[f"K={k:g}, F={r:g}" for k, r in zip(group.K_m_day, group.foundation_ratio)],
    )
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "Sardoba_followup.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("storage", "series", "pair_cache", "los_reference", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    forecast(args.series, args.pair_cache, args.los_reference, args.out)
    seepage(args.storage, args.out)
    summary(args.out)


if __name__ == "__main__":
    main()
