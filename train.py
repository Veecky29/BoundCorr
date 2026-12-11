#!/usr/bin/env python3
"""Train Single or BoundCorr, either one run or a grid of runs.

Examples:
  # one Single run
  python train.py --model single --datasets etth1 --horizons 96 --seeds 2026

  # one BoundCorr run on top of a trained Single checkpoint
  python train.py --model boundcorr --datasets etth1 --horizons 96 --seeds 2026 \
      --single-ckpt checkpoints/single/etth1_single_uniform_h96_s2026.pt

  # formal matched grid: Single, then BoundCorr initialized from that Single
  python train.py --grid main

  # ablations (Traffic and ETTh1, H=96, seed 2026) and the hyperparameter search
  python train.py --grid ablation
  python train.py --grid hp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from boundcorr.training import DATASETS, HORIZONS, SEEDS, run_tag, train_run

# Ablations of BoundCorr (Traffic and ETTh1, H=96, seed 2026).
ABLATIONS = {
    "ablation_mse_only": {"mae_weight": 0.0},
    "ablation_no_mae_constraint": {"mae_weight": 1.0, "disable_mae_constraint": True},
    "ablation_rank4": {"mae_weight": 1.0, "fallback_rank": 4},
}
ABLATION_DATASETS = ("traffic", "etth1")

# Validation-only hyperparameter search (H=96, seed 2026).
HP_RANKS = (4, 8, 16)
HP_LAMBDAS = (0.0, 1.0)
HP_LRS = (1e-4, 1e-3)
HP_DATASETS = ("exchange", "traffic", "etth1")


def hp_name(rank: int, lam: float, lr: float) -> str:
    lam_tag = "0" if lam == 0.0 else "1"
    lr_tag = "1em4" if abs(lr - 1e-4) < 1e-12 else "1em3"
    return f"hp_r{rank}_lam{lam_tag}_lr{lr_tag}"


def find_single_ckpt(args, dataset: str, horizon: int, seed: int) -> Path:
    name = run_tag(dataset, "single", horizon, seed) + ".pt"
    candidates = [Path(args.ckpt_dir) / "single" / name]
    if args.single_ckpt_dir:
        candidates.insert(0, Path(args.single_ckpt_dir) / name)
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"missing Single checkpoint {name}; train it first with --model single "
        f"or pass --single-ckpt-dir"
    )


def common(args) -> dict:
    return dict(
        data_root=args.data_root,
        seq_len=args.seq_len,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        overwrite=args.overwrite,
    )


def run_single_then_boundcorr(args, datasets, horizons, seeds, models) -> None:
    for ds in datasets:
        for h in horizons:
            for s in seeds:
                if "single" in models:
                    train_run(ds, "single", h, s, out_dir=str(Path(args.out_dir) / "single"),
                              ckpt_dir=str(Path(args.ckpt_dir) / "single"), lr=args.lr,
                              batch_size=args.batch_size, **common(args))
                if "boundcorr" in models:
                    ckpt = find_single_ckpt(args, ds, h, s)
                    train_run(ds, "boundcorr", h, s, out_dir=str(Path(args.out_dir) / "bounded"),
                              ckpt_dir=str(Path(args.ckpt_dir) / "bounded"), lr=args.lr,
                              batch_size=args.batch_size, init_single_ckpt=str(ckpt),
                              mae_weight=args.mae_weight, fallback_rank=args.fallback_rank,
                              disable_mae_constraint=args.disable_mae_constraint, **common(args))


def run_ablations(args) -> None:
    for name, extra in ABLATIONS.items():
        for ds in ABLATION_DATASETS:
            ckpt = find_single_ckpt(args, ds, 96, 2026)
            train_run(ds, "boundcorr", 96, 2026, out_dir=str(Path(args.out_dir) / name),
                      ckpt_dir=str(Path(args.ckpt_dir) / name), lr=args.lr,
                      init_single_ckpt=str(ckpt), **extra, **common(args))


def run_hp(args) -> None:
    for ds in HP_DATASETS:
        for rank in HP_RANKS:
            for lam in HP_LAMBDAS:
                for lr in HP_LRS:
                    name = hp_name(rank, lam, lr)
                    ckpt = find_single_ckpt(args, ds, 96, 2026)
                    train_run(ds, "boundcorr", 96, 2026, out_dir=str(Path(args.out_dir) / name),
                              ckpt_dir=str(Path(args.ckpt_dir) / name), lr=lr,
                              init_single_ckpt=str(ckpt), mae_weight=lam, fallback_rank=rank,
                              **common(args))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", choices=["main", "ablation", "hp"], default=None,
                   help="main: Single + BoundCorr over datasets x horizons x seeds; "
                        "ablation: three BoundCorr ablations; hp: hyperparameter search")
    p.add_argument("--model", choices=["single", "boundcorr", "both"], default="both")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--data-root", "--data_root", dest="data_root", default=str(ROOT / "data"))
    p.add_argument("--out-dir", "--out_dir", dest="out_dir", default=str(ROOT / "outputs"))
    p.add_argument("--ckpt-dir", "--ckpt_dir", dest="ckpt_dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--single-ckpt-dir", default=None,
                   help="directory with trained Single checkpoints (default: <ckpt-dir>/single)")
    p.add_argument("--seq-len", type=int, default=720)
    p.add_argument("--batch-size", type=int, default=None, help="default: 64 for ETT, 32 otherwise")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--mae-weight", type=float, default=1.0)
    p.add_argument("--fallback-rank", type=int, default=8)
    p.add_argument("--disable-mae-constraint", action="store_true")
    p.add_argument("--device", default="")
    p.add_argument("--overwrite", action="store_true", help="retrain runs whose result JSON exists")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.grid == "ablation":
        run_ablations(args)
    elif args.grid == "hp":
        run_hp(args)
    else:
        models = ("single", "boundcorr") if args.model == "both" else (args.model,)
        run_single_then_boundcorr(args, args.datasets, args.horizons, args.seeds, models)


if __name__ == "__main__":
    main()
