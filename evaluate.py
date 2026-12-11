#!/usr/bin/env python3
"""Evaluate saved Single or BoundCorr checkpoints on the test split.

Example:
  python evaluate.py --checkpoints checkpoints/bounded --datasets etth1 --horizons 96

Each checkpoint is evaluated on the test split of its dataset with the protocol
used for training (L=720, features=M, drop_last=False). Test MSE/MAE are compared
with the metrics stored in the checkpoint, and all rows are written to
outputs/evaluation/metrics.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from boundcorr.data import get_loaders
from boundcorr.training import batch_for, evaluate, load_checkpoint_model

NAME = re.compile(r"^(?P<ds>[a-z0-9]+)_(?P<expert>single|bounded_corr)_uniform_h(?P<h>\d+)_s(?P<s>\d+)\.pt$")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", required=True, help="checkpoint files or directories")
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--horizons", nargs="+", type=int, default=None)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--device", default="")
    p.add_argument("--out", default=str(ROOT / "outputs" / "evaluation" / "metrics.csv"))
    p.add_argument("--tol", type=float, default=1e-5)
    args = p.parse_args()

    files = []
    for c in args.checkpoints:
        c = Path(c)
        files.extend(sorted(c.rglob("*.pt")) if c.is_dir() else [c])
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    rows = []
    for f in files:
        m = NAME.match(f.name)
        if not m:
            continue
        ds, h, s = m["ds"], int(m["h"]), int(m["s"])
        if args.datasets and ds not in args.datasets:
            continue
        if args.horizons and h not in args.horizons:
            continue
        model, name, blob = load_checkpoint_model(str(f))
        model = model.to(device)
        _, _, test_loader, _ = get_loaders(ds, args.data_root, seq_len=720, pred_len=h, batch_size=batch_for(ds))
        test = evaluate(model, test_loader, device)
        stored = blob.get("result", {})
        ok = (abs(test["mse"] - stored.get("test_mse", test["mse"])) <= args.tol
              and abs(test["mae"] - stored.get("test_mae", test["mae"])) <= args.tol)
        row = {
            "checkpoint": f.name,
            "dataset": ds,
            "model": "BoundCorr" if name == "boundcorr" else "Single",
            "horizon": h,
            "seed": s,
            "test_mse": f"{test['mse']:.6f}",
            "test_mae": f"{test['mae']:.6f}",
            "stored_test_mse": stored.get("test_mse", ""),
            "stored_test_mae": stored.get("test_mae", ""),
            "matches_stored": ok,
        }
        if name == "boundcorr":
            row["alpha"] = f"{float(model.alpha().item()):.6f}"
        rows.append(row)
        print(f"{f.name}: test MSE {test['mse']:.6f} MAE {test['mae']:.6f} matches_stored={ok}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["checkpoint", "dataset", "model", "horizon", "seed", "test_mse", "test_mae",
              "stored_test_mse", "stored_test_mae", "matches_stored", "alpha"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {out} ({len(rows)} checkpoints)")


if __name__ == "__main__":
    main()
