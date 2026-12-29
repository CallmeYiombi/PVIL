"""Unpack the crop zarr into the memmaps training reads, on overlay storage, so that runs on one
dataset share the page cache.

Run: source scripts/env.sh && python scripts/cache_crops.py rxrx1 [--chunk 8192]
      python scripts/cache_crops.py jump_cp --preprocess-config configs/preprocess/jump_cp.yaml
     python scripts/cache_crops.py rxrx1 --masks-all-only adds only masks_all.u1, for the N view, and
     leaves the existing files alone.
A uint16 crop, as in JUMP, is mapped to uint8 with `intensity` of the preprocess config, that is the
per-plate channel quantiles.
The per-plate lo and hi are stored as intensity_norm.parquet in both crops_dir and the cache.
Input: pvil_data/crops/<dataset>/{crops.zarr, cells.parquet}
Output: <crop_cache_dir>/<dataset>/{images.u8, masks.u1, cells.parquet, meta.json}
  masks.u1 [N, 2, s, s]: channel 0 is the nucleus of the centre cell and channel 1 the centre cell, in
  the labelling of center_label. The neighbour masks live only in the zarr.
  masks_all.u1 [N, 1, s, s], from --masks-all-only, is a bitfield: bit 0 is any nucleus (nuc_mask > 0)
  and bit 1 any cell (cell_mask > 0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.data.dataset import MASK_ALL_CELL, MASK_ALL_NUC  # noqa: E402
from pvil.data.intensity import plate_quantile_to_u8  # noqa: E402


def encode_masks_all(nuc_lab: np.ndarray, cell_lab: np.ndarray) -> np.ndarray:
    """Two label masks [n, s, s] -> a uint8 bitfield [n, s, s]."""
    return ((nuc_lab > 0) * MASK_ALL_NUC | (cell_lab > 0) * MASK_ALL_CELL).astype(np.uint8)


def masks_all_only(root, dst: Path, chunk: int):
    """Build masks_all.u1 alone, leaving the existing cache (images.u8, masks.u1) untouched; meta.json is
    updated atomically."""
    meta = json.loads((dst / "meta.json").read_text())
    n, s = meta["n"], meta["crop_size"]
    assert root["nuc_mask"].shape == (n, s, s), (root["nuc_mask"].shape, n, s)
    tmp = dst / "masks_all.u1.tmp"
    out = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n, 1, s, s))
    t0 = time.time()
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        out[a:b, 0] = encode_masks_all(root["nuc_mask"][a:b], root["cell_mask"][a:b])
        if (a // chunk) % 20 == 0 or b == n:
            print(f"masks_all {b:,}/{n:,} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out.flush()
    del out
    tmp.rename(dst / "masks_all.u1")
    meta["masks_all"] = {"file": "masks_all.u1", "shape": [n, 1, s, s], "bits": {"nuc": MASK_ALL_NUC, "cell": MASK_ALL_CELL},
                         "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (dst / "meta.json.tmp").write_text(json.dumps(meta, indent=2))
    (dst / "meta.json.tmp").rename(dst / "meta.json")
    print("DONE masks_all", dst, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--preprocess-config", default=None, help="required for uint16 crops: the intensity settings")
    ap.add_argument("--masks-all-only", action="store_true", help="add only masks_all.u1, for the N view, to an existing cache")
    args = ap.parse_args()
    import zarr

    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    src = Path(paths.crops_dir) / args.dataset
    dst = Path(paths.crop_cache_dir) / args.dataset
    dst.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(src / "crops.zarr"), mode="r")
    if args.masks_all_only:
        return masks_all_only(root, dst, args.chunk)
    cells = pd.read_parquet(src / "cells.parquet")
    n, c, s, _ = root["images"].shape
    dtype = root["images"].dtype
    assert len(cells) == n and dtype in (np.uint8, np.uint16), (len(cells), n, dtype)
    center = cells.center_label.to_numpy()
    assert (center > 0).all(), "some crop has a centre label of 0"
    norm = None
    if dtype == np.uint16:
        assert args.preprocess_config, "a uint16 crop needs --preprocess-config for the intensity settings"
        pre = OmegaConf.load(REPO / args.preprocess_config)
        norm = pre.intensity
        assert norm.method == "plate_quantile", norm.method
        q = tuple(float(v) for v in norm.q)
        ch_names = list(pre.channels.names)
        assert len(ch_names) == c

    img = np.memmap(dst / "images.u8", dtype=np.uint8, mode="w+", shape=(n, c, s, s))
    msk = np.memmap(dst / "masks.u1", dtype=np.uint8, mode="w+", shape=(n, 2, s, s))
    t0 = time.time()
    if norm is None:
        spans = [(a, min(a + args.chunk, n)) for a in range(0, n, args.chunk)]
    else:
        pk = cells.plate_key.to_numpy()
        starts = np.flatnonzero(np.r_[True, pk[1:] != pk[:-1]])
        assert len(starts) == cells.plate_key.nunique(), "the crops of a plate are not contiguous"
        spans = list(zip(starts, np.r_[starts[1:], n]))
    stats = []
    for i, (a, b) in enumerate(spans):
        x = root["images"][a:b]
        if norm is None:
            img[a:b] = x
        else:
            img[a:b], lo, hi = plate_quantile_to_u8(x, q)
            row = cells.iloc[a]
            stats += [{"plate_key": row.plate_key, "source": row.source, "channel": ch, "lo": lo[j], "hi": hi[j],
                       "n_crops": int(b - a)} for j, ch in enumerate(ch_names)]
        lab = center[a:b, None, None]
        msk[a:b, 0] = root["nuc_mask"][a:b] == lab
        msk[a:b, 1] = root["cell_mask"][a:b] == lab
        if norm is None or (i + 1) % 20 == 0 or b == n:
            print(f"[{i + 1}/{len(spans)}] {b:,}/{n:,} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    img.flush()
    msk.flush()
    shutil.copy2(src / "cells.parquet", dst / "cells.parquet")
    summ = src / "sampling_summary.json"
    meta = {"dataset": args.dataset, "n": int(n), "n_channels": int(c), "crop_size": int(s), "source": str(src),
            "sampling_summary_sha256": hashlib.sha256(summ.read_bytes()).hexdigest(),
            "cells_parquet_sha256": hashlib.sha256((src / "cells.parquet").read_bytes()).hexdigest(),
            "source_dtype": str(np.dtype(dtype)), "intensity": None}
    if norm is not None:
        sp = src / "intensity_norm.parquet"
        pd.DataFrame(stats).to_parquet(sp, index=False)
        shutil.copy2(sp, dst / "intensity_norm.parquet")
        meta["intensity"] = {"method": norm.method, "q": list(q), "preprocess_config": args.preprocess_config,
                             "intensity_norm_sha256": hashlib.sha256(sp.read_bytes()).hexdigest()}
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print("DONE", dst, flush=True)


if __name__ == "__main__":
    main()
