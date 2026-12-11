#!/usr/bin/env python3
"""Recompute the result tables in results/ from the per-run JSON files in results/runs/.

Outputs (written to results/):
  runs.csv                 one row per Single / BoundCorr run of the matched grid
  main_results.csv         matched Single vs BoundCorr, three-seed mean and sample SD,
                           relative change and two-sided Welch t-test
  robustness.csv           BoundCorr seed-level test MSE/MAE with three-seed mean and SD
  dataset_averages.csv     dataset-level averages over the four horizons
  ablation_summary.csv     single-seed ablations on Traffic and ETTh1, H=96, seed 2026
  hp_search.csv            validation-only hyperparameter search, H=96, seed 2026
  logs/<group>/...csv      per-epoch training histories
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = ["etth1", "etth2", "ettm1", "ettm2", "electricity", "traffic", "exchange"]
HORIZONS = [96, 192, 336, 720]
SEEDS = [2026, 2027, 2028]
HP_DATASETS = ["exchange", "traffic", "etth1"]
ABLATIONS = [
    ("ablation_mse_only", "MSE-only loss"),
    ("ablation_no_mae_constraint", "No validation-MAE constraint"),
    ("ablation_rank4", "Fallback rank 4"),
]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def run_path(runs: Path, group: str, dataset: str, model: str, horizon: int, seed: int) -> Path:
    expert = "bounded_corr" if model == "boundcorr" else "single"
    return runs / group / f"{dataset}_{expert}_uniform_h{horizon}_s{seed}.json"


def selected_epoch(d: dict):
    for row in d["history"]:
        if abs(row["val_mse"] - d["best_val_mse"]) < 1e-12:
            return row["epoch"]
    return None


def welch_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Welch t-test p-value (descriptive; n = 3 per group)."""
    from scipy import stats  # optional dependency
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def write(path: Path, rows, fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt(x, n=6):
    return "" if x is None else f"{x:.{n}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--logs", type=Path, default=ROOT / "logs")
    args = p.parse_args()
    try:
        import scipy  # noqa: F401
        have_scipy = True
    except ImportError:
        have_scipy = False

    # ---- matched grid ----
    runs_rows, seed_rows = [], []
    grid = {}
    for ds in DATASETS:
        for h in HORIZONS:
            for s in SEEDS:
                sj = load(run_path(args.runs, "single", ds, "single", h, s))
                bj = load(run_path(args.runs, "bounded", ds, "boundcorr", h, s))
                grid[ds, h, s] = (sj, bj)
                for model, d in (("Single", sj), ("BoundCorr", bj)):
                    runs_rows.append({
                        "dataset": ds, "horizon": h, "seed": s, "model": model,
                        "test_mse": fmt(d["test_mse"], 9), "test_mae": fmt(d["test_mae"], 9),
                        "best_val_mse": fmt(d["best_val_mse"], 9),
                        "selected_epoch": selected_epoch(d),
                        "alpha": fmt(d.get("test_alpha"), 9) if model == "BoundCorr" else "",
                        "trainable_params": d["params"],
                    })
                seed_rows.append({
                    "dataset": ds, "horizon": h, "seed": s,
                    "single_mse": fmt(sj["test_mse"]), "single_mae": fmt(sj["test_mae"]),
                    "bounded_mse": fmt(bj["test_mse"]), "bounded_mae": fmt(bj["test_mae"]),
                    "alpha": fmt(bj["test_alpha"]),
                })
    write(args.out / "runs.csv", runs_rows)
    write(args.out / "seed_level_results.csv", seed_rows)

    summary, robust = [], []
    for ds in DATASETS:
        for h in HORIZONS:
            sm = np.array([grid[ds, h, s][0]["test_mse"] for s in SEEDS])
            sa = np.array([grid[ds, h, s][0]["test_mae"] for s in SEEDS])
            bm = np.array([grid[ds, h, s][1]["test_mse"] for s in SEEDS])
            ba = np.array([grid[ds, h, s][1]["test_mae"] for s in SEEDS])
            al = [grid[ds, h, s][1]["test_alpha"] for s in SEEDS]
            row = {
                "dataset": ds, "horizon": h,
                "single_mse_mean": fmt(sm.mean()), "single_mse_sd": fmt(sm.std(ddof=1)),
                "bounded_mse_mean": fmt(bm.mean()), "bounded_mse_sd": fmt(bm.std(ddof=1)),
                "mse_rel_pct": f"{(bm.mean() / sm.mean() - 1) * 100:.3f}",
                "welch_p_mse": f"{welch_p(bm, sm):.4f}" if have_scipy else "",
                "single_mae_mean": fmt(sa.mean()), "single_mae_sd": fmt(sa.std(ddof=1)),
                "bounded_mae_mean": fmt(ba.mean()), "bounded_mae_sd": fmt(ba.std(ddof=1)),
                "mae_rel_pct": f"{(ba.mean() / sa.mean() - 1) * 100:.3f}",
                "welch_p_mae": f"{welch_p(ba, sa):.4f}" if have_scipy else "",
            }
            for s, a in zip(SEEDS, al):
                row[f"alpha_{s}"] = fmt(a)
            summary.append(row)
            r = {"dataset": ds, "horizon": h}
            for s, m_, a_ in zip(SEEDS, bm, ba):
                r[f"mse_{s}"] = fmt(m_)
            r["mse_mean"] = fmt(bm.mean())
            r["mse_sd"] = fmt(bm.std(ddof=1))
            for s, a_ in zip(SEEDS, ba):
                r[f"mae_{s}"] = fmt(a_)
            r["mae_mean"] = fmt(ba.mean())
            r["mae_sd"] = fmt(ba.std(ddof=1))
            robust.append(r)
    write(args.out / "main_results.csv", summary)
    write(args.out / "robustness.csv", robust)

    # ---- dataset averages (ratio of sums over the four horizon means) ----
    avg_rows = []
    tot = {k: 0.0 for k in ("sm", "bm", "sa", "ba")}
    for ds in DATASETS:
        vals = {k: 0.0 for k in tot}
        for h in HORIZONS:
            vals["sm"] += np.mean([grid[ds, h, s][0]["test_mse"] for s in SEEDS])
            vals["bm"] += np.mean([grid[ds, h, s][1]["test_mse"] for s in SEEDS])
            vals["sa"] += np.mean([grid[ds, h, s][0]["test_mae"] for s in SEEDS])
            vals["ba"] += np.mean([grid[ds, h, s][1]["test_mae"] for s in SEEDS])
        for k in tot:
            tot[k] += vals[k]
        avg_rows.append({
            "dataset": ds,
            "single_mse": fmt(vals["sm"] / 4), "bounded_mse": fmt(vals["bm"] / 4),
            "mse_rel_pct": f"{(vals['bm'] / vals['sm'] - 1) * 100:.3f}",
            "single_mae": fmt(vals["sa"] / 4), "bounded_mae": fmt(vals["ba"] / 4),
            "mae_rel_pct": f"{(vals['ba'] / vals['sa'] - 1) * 100:.3f}",
        })
    avg_rows.append({
        "dataset": "all",
        "single_mse": fmt(tot["sm"] / 28), "bounded_mse": fmt(tot["bm"] / 28),
        "mse_rel_pct": f"{(tot['bm'] / tot['sm'] - 1) * 100:.3f}",
        "single_mae": fmt(tot["sa"] / 28), "bounded_mae": fmt(tot["ba"] / 28),
        "mae_rel_pct": f"{(tot['ba'] / tot['sa'] - 1) * 100:.3f}",
    })
    write(args.out / "dataset_averages.csv", avg_rows)

    # ---- ablations ----
    abl_rows = []
    for ds in ("traffic", "etth1"):
        sj, bj = grid[ds, 96, 2026]
        entries = [("Single (matched)", sj), ("BoundCorr (full)", bj)]
        for group, label in ABLATIONS:
            entries.append((label, load(run_path(args.runs, group, ds, "boundcorr", 96, 2026))))
        for label, d in entries:
            abl_rows.append({
                "dataset": ds, "horizon": 96, "seed": 2026, "variant": label,
                "test_mse": fmt(d["test_mse"]), "test_mae": fmt(d["test_mae"]),
                "mse_rel_vs_single_pct": "" if label.startswith("Single") else f"{(d['test_mse'] / sj['test_mse'] - 1) * 100:.3f}",
                "mae_rel_vs_single_pct": "" if label.startswith("Single") else f"{(d['test_mae'] / sj['test_mae'] - 1) * 100:.3f}",
                "alpha": fmt(d.get("test_alpha")) if "test_alpha" in d else "",
                "selected_epoch": selected_epoch(d),
            })
    write(args.out / "ablation_summary.csv", abl_rows)

    # ---- hyperparameter search ----
    def hp_run(rank, lam, lr, ds):
        name = f"{ds}_bounded_corr_uniform_h96_s2026.json"
        lr_tag = "1em4" if abs(lr - 1e-4) < 1e-12 else "1em3"
        cands = [args.runs / f"hp_r{rank}_lam{int(lam)}_lr{lr_tag}" / name]
        if rank == 8 and lam == 1.0 and lr_tag == "1em3":
            cands.append(args.runs / "bounded" / name)
        if rank == 8 and lam == 0.0 and lr_tag == "1em3":
            cands.append(args.runs / "ablation_mse_only" / name)
        if rank == 4 and lam == 1.0 and lr_tag == "1em3":
            cands.append(args.runs / "ablation_rank4" / name)
        for c in cands:
            if c.exists():
                return load(c), c.relative_to(args.runs).as_posix()
        raise FileNotFoundError(name)

    hp_rows = []
    for rank in (4, 8, 16):
        for lam in (0.0, 1.0):
            for lr in (1e-4, 1e-3):
                row = {"fallback_rank": rank, "lambda": int(lam), "lr": f"{lr:g}"}
                rels = []
                for ds in HP_DATASETS:
                    d, src = hp_run(rank, lam, lr, ds)
                    v0 = d["history"][0]["val_mse"]
                    rel = (d["best_val_mse"] / v0 - 1) * 100
                    rels.append(rel)
                    row[f"{ds}_val_rel_pct"] = f"{rel:.3f}"
                    row[f"{ds}_selected_epoch"] = selected_epoch(d)
                    row[f"{ds}_alpha"] = fmt(d["test_alpha"])
                    row[f"{ds}_test_mse"] = fmt(d["test_mse"])
                    row[f"{ds}_test_mae"] = fmt(d["test_mae"])
                    row[f"{ds}_source"] = src
                row["avg_val_rel_pct"] = f"{np.mean(rels):.3f}"
                row["default"] = int(rank == 8 and lam == 1.0 and lr == 1e-3)
                hp_rows.append(row)
    hp_rows.sort(key=lambda r: float(r["avg_val_rel_pct"]))
    for i, r in enumerate(hp_rows, 1):
        r["rank_by_validation"] = i
    fields = ["rank_by_validation"] + [k for k in hp_rows[0] if k != "rank_by_validation"]
    write(args.out / "hp_search.csv", hp_rows, fields)

    # ---- per-epoch logs ----
    n_logs = 0
    for f in sorted(args.runs.rglob("*.json")):
        d = load(f)
        group = f.parent.name
        keys = ["epoch", "train_loss", "train_mse", "val_mse", "val_mae", "alpha", "sec"]
        rows = []
        for hrow in d["history"]:
            r = {k: hrow.get(k, "") for k in keys}
            if "alpha" not in hrow and hrow.get("gate_mean") and d.get("expert") == "bounded_corr":
                r["alpha"] = hrow["gate_mean"][0]
            if "train_loss" not in hrow and "train_mse" in hrow:
                r["train_loss"] = hrow["train_mse"]
            rows.append(r)
        out = args.logs / group / (f.stem + ".csv")
        write(out, rows, keys)
        n_logs += 1
    print(f"wrote summaries to {args.out} and {n_logs} per-epoch logs to {args.logs}")


if __name__ == "__main__":
    main()
