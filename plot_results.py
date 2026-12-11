#!/usr/bin/env python3
"""Redraw the relative-change plot of BoundCorr versus Single from results/seed_level_results.csv.

Writes figures/relative_change_redrawn.png and .svg. The paper figures in figures/
and analysis/figures/ are included as rendered.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASETS = ["etth1", "etth2", "ettm1", "ettm2", "electricity", "traffic", "exchange"]
LABELS = {"etth1": "ETTh1", "etth2": "ETTh2", "ettm1": "ETTm1", "ettm2": "ETTm2",
          "electricity": "Electricity", "traffic": "Traffic", "exchange": "Exchange"}
HORIZONS = [96, 192, 336, 720]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=ROOT / "results" / "seed_level_results.csv")
    p.add_argument("--out", type=Path, default=ROOT / "figures" / "relative_change_redrawn")
    args = p.parse_args()
    df = pd.read_csv(args.csv)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, metric in zip(axes, ("mse", "mae")):
        for i, ds in enumerate(DATASETS):
            for j, h in enumerate(HORIZONS):
                g = df[(df.dataset == ds) & (df.horizon == h)]
                x = i * 5 + j
                rel = (g[f"bounded_{metric}"] / g[f"single_{metric}"] - 1) * 100
                ax.scatter([x] * len(rel), rel, s=14, facecolors="none", edgecolors="gray")
                mean_rel = (g[f"bounded_{metric}"].mean() / g[f"single_{metric}"].mean() - 1) * 100
                ax.scatter([x], [mean_rel], s=28, color="C0" if metric == "mse" else "C1")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"Relative test {metric.upper()} change (%)")
        ax.set_xticks([i * 5 + 1.5 for i in range(len(DATASETS))])
        ax.set_xticklabels([LABELS[d] for d in DATASETS], rotation=0)
        ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, 0.005, "Within each dataset: horizons 96, 192, 336, 720. Open circles: seeds 2026/2027/2028; filled: three-seed mean.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out) + ".png", dpi=200)
    fig.savefig(str(args.out) + ".svg")
    print(f"wrote {args.out}.png/.svg")


if __name__ == "__main__":
    main()
