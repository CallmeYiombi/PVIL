"""cp_measure features of the cell at the centre of each crop, averaged to wells: the targets of the
CP feature prediction task. CPU only.

Run: source scripts/env.sh && python scripts/compute_cp_features.py rxrx3_core [--workers 64] [--limit 2000]
Input: <crops_dir>/<dataset>/{cells.parquet, crops.zarr}
Output: <cp_features_dir>/<dataset>[_smoke]/shards/<i>.npy, cells by features in float32 and in crop
      order, plus
      wells.parquet (the well means, before filtering), columns.json and info.json.
A shard that already exists is skipped, so the same command resumes after an interruption. The crops
of the held-out batch are measured as well, since these are evaluation targets and never enter training.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval import run_info  # noqa: E402
from pvil.eval.cp_features import OBJECTS, WellAccumulator, featurize_crop, feature_columns, make_config  # noqa: E402

_W: dict = {}


def _init(zarr_path: str, center: np.ndarray, n_channels: int, n_per_obj: int):
    import zarr

    _W.update(g=zarr.open_group(zarr_path, mode="r"), center=center, cfg=make_config(n_channels), n=n_per_obj)


def _work(job: tuple[int, int, str]) -> tuple[int, int, float]:
    start, end, path = job
    g, t0 = _W["g"], time.time()
    img, nuc, cell = g["images"][start:end], g["nuc_mask"][start:end], g["cell_mask"][start:end]
    out = np.full((end - start, len(OBJECTS) * _W["n"]), np.nan, np.float32)
    n_fail = 0
    for k in range(end - start):
        try:
            out[k] = featurize_crop(img[k], nuc[k], cell[k], int(_W["center"][start + k]), _W["cfg"], _W["n"])
        except Exception:
            n_fail += 1
    tmp = path + ".tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, path)
    return start, n_fail, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--shard-size", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="smoke run: the first N crops only, written to <dataset>_smoke")
    args = ap.parse_args()
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    src = Path(paths.crops_dir) / args.dataset
    out = Path(paths.cp_features_dir) / (args.dataset + ("_smoke" if args.limit else ""))
    (out / "shards").mkdir(parents=True, exist_ok=True)

    import zarr

    cells = pd.read_parquet(src / "cells.parquet", columns=["crop_index", "center_label", "well_key"])
    assert (cells.crop_index.to_numpy() == np.arange(len(cells))).all()
    if args.limit:
        cells = cells.iloc[:args.limit]
    n_ch = zarr.open_group(str(src / "crops.zarr"), mode="r")["images"].shape[1]
    cfg = make_config(n_ch)
    cols = feature_columns(cfg, n_ch)
    n_per_obj = len(cols) // len(OBJECTS)
    (out / "columns.json").write_text(json.dumps(cols))

    bounds = list(range(0, len(cells), args.shard_size)) + [len(cells)]
    jobs = [(s, e, str(out / "shards" / f"{i:05d}.npy")) for i, (s, e) in enumerate(zip(bounds[:-1], bounds[1:]))]
    todo = [j for j in jobs if not Path(j[2]).exists()]
    print(f"{args.dataset}: {len(cells):,} crops, {len(cols)} features, shards {len(jobs)} (todo {len(todo)}), "
          f"workers {args.workers}", flush=True)
    t0, n_fail, done = time.time(), {}, 0
    with get_context("spawn").Pool(args.workers, initializer=_init,
                                   initargs=(str(src / "crops.zarr"), cells.center_label.to_numpy(), n_ch,
                                             n_per_obj)) as pool:
        for start, nf, sec in pool.imap_unordered(_work, todo):
            n_fail[start] = nf
            done += 1
            if done % 10 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"[{done}/{len(todo)}] {el / 60:.1f} min, ETA {el / done * (len(todo) - done) / 60:.1f} min, "
                      f"last shard {sec:.0f} s, failed so far {sum(n_fail.values())}", flush=True)

    acc = WellAccumulator(cells, len(cols))
    n_nan_rows = 0
    for s, _, p in jobs:
        f = np.load(p)
        n_nan_rows += int((~np.isfinite(f).any(axis=1)).sum())
        acc.add(s, f)
    xw, meta = acc.result()
    pd.concat([meta, pd.DataFrame(xw, columns=cols)], axis=1).to_parquet(out / "wells.parquet", index=False)
    info = {"dataset": args.dataset, "n_crops": len(cells), "n_wells": len(meta), "n_features": len(cols),
            "objects": list(OBJECTS), "intensity_scale": "dtype max", "config": cfg,
            "n_crops_all_nan": n_nan_rows, "n_crops_exception_this_run": int(sum(n_fail.values())),
            "wall_sec_this_run": time.time() - t0, "workers": args.workers, "shard_size": args.shard_size,
            "run_info": run_info.collect(None, None, dataset=args.dataset)}
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    print("saved", out, "| all-NaN crops", n_nan_rows, flush=True)


if __name__ == "__main__":
    main()
