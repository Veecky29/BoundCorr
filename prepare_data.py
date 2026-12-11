#!/usr/bin/env python3
"""Download and checksum-verify the benchmark CSVs used by BoundCorr.

Files are placed under data/ in the layout expected by boundcorr.data:
  data/ETT-small/ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
  data/electricity/electricity.csv
  data/traffic/traffic.csv
  data/exchange_rate/exchange_rate.csv

Use --source-dir to copy files that are already downloaded instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "configs" / "datasets.json").read_text())["datasets"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(manifest), default=list(manifest))
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument("--source-dir", type=Path, default=None,
                   help="folder that already contains the CSV files (searched recursively by file name)")
    args = p.parse_args()

    for name in args.datasets:
        spec = manifest[name]
        target = args.out / spec["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) == spec["sha256"]:
            print(name, "ready")
            continue
        tmp = target.with_suffix(".download")
        if args.source_dir:
            hits = list(Path(args.source_dir).rglob(Path(spec["file"]).name))
            if not hits:
                raise FileNotFoundError(f"{Path(spec['file']).name} not found under {args.source_dir}")
            shutil.copyfile(hits[0], tmp)
        else:
            for attempt in range(3):
                try:
                    req = urllib.request.Request(spec["source_url"], headers={"User-Agent": "Python/3"})
                    with urllib.request.urlopen(req, timeout=300) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
        if sha256(tmp) != spec["sha256"]:
            tmp.unlink()
            raise ValueError(f"{name}: file checksum does not match configs/datasets.json")
        tmp.replace(target)
        print(name, "ready")


if __name__ == "__main__":
    main()
