"""Cell images and segmentation outlines for Figure 1, built from one training-batch crop.

Only JUMP-CP images (cpg0016, CC0 1.0) are used; no RxRx1 or RxRx3-core image is read or derived.
Held-out and validation batch crops are refused.

Writes <out>/{C,N,S,CD,SD}.png, the five views built with the code training uses
(`pvil.data.views.make_view`; only the display stretch and colour mapping are specific to the
figure), and <out>/outlines.json, the segmentation outlines as SVG paths in crop pixel coordinates:
{"size", "crop_index", "centre": label, "cells": [{"label", "area", "d"}], "nuclei": [{"label", "d"}]}.
The crop store is read directly; the training cache is not needed.

Run: source scripts/env.sh && python scripts/make_fig1_views.py --crop-index 600051 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr
from omegaconf import OmegaConf
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from skimage import measure

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from make_fig_images import VIEWS, to_rgb  # noqa: E402
from pvil.data.dataset import CropStore  # noqa: E402
from pvil.data.views import make_view, to_input  # noqa: E402

UP = 4
SIZE, PX = 448, 256


def to_u8(x: np.ndarray, norm: pd.DataFrame) -> np.ndarray:
    """uint16 crop [C, s, s] -> uint8, as the training cache stores it. norm holds the plate's per-channel lo and hi."""
    lo, hi = (norm[k].to_numpy(np.float64)[:, None, None] for k in ("lo", "hi"))
    y = (x.astype(np.float32) - lo.astype(np.float32)) / (hi - lo).astype(np.float32)
    return np.rint(np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)


def outline(m: np.ndarray, sigma: float = 1.1, tol: float = 0.12) -> str:
    """Binary mask -> a smooth closed path. Cells cut by the crop edge are closed along that edge."""
    g = gaussian_filter(zoom(m.astype(float), UP, order=0), sigma * UP, mode="nearest")
    d = ""
    for c in measure.find_contours(np.pad(g, 1), 0.5):
        c = measure.approximate_polygon(c, tol * UP)
        if len(c) < 5:
            continue
        xy = np.clip((c[:, ::-1] - 0.5) / UP, 0, m.shape[0])
        d += "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in xy[:-1]) + " Z "
    return d.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop-index", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-area", type=int, default=20, help="skip outlines for edge fragments smaller than this, in pixels")
    a = ap.parse_args()
    i = a.crop_index
    crops = Path(OmegaConf.load(REPO / "configs/paths.yaml").crops_dir) / "jump_cp"
    pre, cfg = (OmegaConf.load(REPO / "configs" / f) for f in ("preprocess/jump_cp.yaml", "base_cpbg.yaml"))
    names = list(pre.channels.names)
    dna = names.index(pre.channels.nucleus)
    root = zarr.open(str(crops / "crops.zarr"), mode="r")
    n, c, s, _ = root["images"].shape

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "cells.parquet").symlink_to((crops / "cells.parquet").resolve())
        (tmp / "meta.json").write_text(json.dumps({"n": n, "n_channels": c, "crop_size": s}))
        store = CropStore(tmp, val_batch=str(OmegaConf.load(REPO / "configs/splits/jump_cp.yaml").val_batch))
    if i not in store.indices("train"):
        raise SystemExit("the figure uses training-batch crops only")
    row = store.cells.iloc[i]
    cen = int(row.center_label)

    norm = pd.read_parquet(crops / "intensity_norm.parquet").query("plate_key == @row.plate_key").set_index("channel").loc[names]
    cell, nuc = (np.asarray(root[k][i]).astype(int) for k in ("cell_mask", "nuc_mask"))
    t = lambda z: torch.from_numpy(z[None])                  # noqa: E731
    x, m_n, m_c, m_all = to_input(t(to_u8(np.asarray(root["images"][i]), norm)), t(nuc == cen), t(cell == cen), SIZE,
                                  masks_all=(t(nuc > 0), t(cell > 0)))
    k = SIZE / cfg.data.input_size
    patch = {"size": round(cfg.data.views.cd_patch_size * k), "inset": round(cfg.data.views.cd_patch_inset * k)}
    vs = {v: make_view(x, m_n, m_c, v, dna, torch.tensor(store.density[[i]]), patch, m_all)[0].numpy() for v in VIEWS}
    lo, hi = (np.percentile(vs["C"], q, axis=(1, 2), keepdims=True) for q in (1.0, 99.5))
    a.out.mkdir(parents=True, exist_ok=True)
    for v in VIEWS:
        im = Image.fromarray((to_rgb(vs[v], lo, hi, names) * 255 + 0.5).astype(np.uint8))
        im.resize((PX, PX), Image.LANCZOS).save(a.out / f"{v}.png", optimize=True)

    lab = [int(q) for q in np.unique(cell) if q and ((cell == q).sum() >= a.min_area or q == cen)]
    out = {"size": s, "crop_index": i, "centre": cen,
           "cells": [{"label": q, "area": int((cell == q).sum()), "d": outline(cell == q)} for q in lab],
           "nuclei": [{"label": q, "d": outline(nuc == q)} for q in lab if (nuc == q).sum() >= 40]}
    (a.out / "outlines.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{row.fov_id} | crop {i}, centre {cen} | {row.fov_n_cells} cells in the field, density {store.density[i]:.4f} "
          f"| outlines: {len(out['cells'])} cells, {len(out['nuclei'])} nuclei")


if __name__ == "__main__":
    main()
