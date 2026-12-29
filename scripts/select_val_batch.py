"""Choose the P-strict validation batch of each dataset and write it to configs/splits/<dataset>.yaml.

Run: source scripts/env.sh && python scripts/select_val_batch.py rxrx1 rxrx3_core jump_cp
Input: <crop_cache_dir>/<dataset>/cells.parquet. The rule is in src/pvil/data/splits.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.data.splits import select_val_batch, well_counts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    args = ap.parse_args()
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    for ds in args.datasets:
        cells = pd.read_parquet(Path(paths.crop_cache_dir) / ds / "cells.parquet",
                                columns=["well_key", "source", "is_heldout_batch"])
        val = select_val_batch(cells)
        w = well_counts(cells)
        out = {"dataset": ds, "val_batch": str(val),
               "heldout_batch": sorted(map(str, cells[cells.is_heldout_batch].source.unique())),
               "rule": "the training batch with the median number of wells; the smaller of the two middle "
                         "batches when the count is even, and the first by name on a tie",
               "train_batch_wells": {str(k): int(v) for k, v in sorted(w.items(), key=lambda kv: (kv[1], str(kv[0])))}}
        dst = REPO / "configs/splits" / f"{ds}.yaml"
        OmegaConf.save(OmegaConf.create(out), dst)
        print(ds, "val_batch =", val, "→", dst)


if __name__ == "__main__":
    main()
