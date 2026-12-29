"""Qualitative image figure: (a) the five input views the model sees, and (b) one compound as it is
imaged in different batches.

Only JUMP-CP images (cpg0016, CC0 1.0) are used. Neither the RxRx1 nor the RxRx3-core images, nor
anything derived from them, are redistributed.
Only crops of the training batches are read; the held-out and validation batches are not used.
The views are built with the code training uses (`pvil.data.views.make_view`); only the display
stretch and gamma are specific to the figure.

Run: source scripts/env.sh && python scripts/make_fig_images.py \
        --image-config configs/HP/trials/pvil11_t2_jump_cp.yaml --out docs/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from pvil.data.dataset import CropStore  # noqa: E402
from pvil.data.views import make_view, to_input  # noqa: E402
from train import load_config  # noqa: E402

from make_fig_overview import FS_SMALL, FS_TINY, INK, MUTED, RGB_FROM, pick_cell  # noqa: E402

VIEWS = ("C", "N", "S", "CD", "SD")


def store_of(cfg) -> CropStore:
    val_batch = str(OmegaConf.load(REPO / "configs/splits" / f"{cfg.dataset}.yaml").val_batch)
    return CropStore(Path(cfg.paths.crop_cache_dir) / cfg.dataset, val_batch=val_batch)


def views_of(store: CropStore, idx: int, cfg, names: list[str], dna: int) -> dict:
    """Build the five views of one crop with the code training uses, without augmentation."""
    img, nuc, cell, _, nuc_all, cell_all = store.load([idx], with_all=True)
    x, m_n, m_c, ma = to_input(img, nuc, cell, cfg.data.input_size, masks_all=(nuc_all, cell_all))
    d = torch.tensor(store.density[[idx]])
    patch = {"size": cfg.data.views.cd_patch_size, "inset": cfg.data.views.cd_patch_inset}
    with torch.no_grad():
        return {v: make_view(x, m_n, m_c, v, dna, d, patch, ma)[0].numpy() for v in VIEWS}


def to_rgb(a: np.ndarray, lo: np.ndarray, hi: np.ndarray, names: list[str], gamma: float = 0.9) -> np.ndarray:
    z = np.clip((a - lo) / np.maximum(hi - lo, 1e-6), 0, 1) ** gamma
    return np.stack([np.mean([z[names.index(c)] for c in RGB_FROM[k]], axis=0) for k in "RGB"], -1)


def pick_in(store: CropStore, rows, n_cand: int = 120) -> int | None:
    """One crop from the given subset of the crop table whose centre cell is large and has many neighbours."""
    ok = rows[rows.border_ok & (rows.fov_n_cells >= 8)].sort_values(["fov_n_cells", "crop_index"],
                                                                    ascending=[False, True])
    cand = ok.crop_index.to_numpy()[:n_cand]
    if cand.size == 0:
        return None
    _, _, cell, _, _, cell_all = store.load(cand, with_all=True)
    cen = cell.float().mean((1, 2)).numpy()
    nb = cell_all.float().mean((1, 2)).numpy() - cen
    big = cen >= 0.18
    if not big.any():
        big = cen >= np.quantile(cen, 0.9)
    return int(cand[int(np.argmax(np.where(big, nb, -1.0)))])


def batch_examples(store: CropStore, cfg, names: list[str], dna: int, n_src: int = 4):
    """Take the compound with the most cells and pick one crop of it and one control (DMSO) crop from each
    of three training batches."""
    tr = store.cells.iloc[store.indices("train")]
    pert = tr[tr.role == "perturbation"]
    counts = pert.groupby(["label", "source"]).size().unstack(fill_value=0)
    wide = counts[(counts > 40).sum(1) >= n_src]
    if wide.empty:
        raise SystemExit("no compound occurs in three batches often enough")
    lab = wide.sum(1).sort_values(ascending=False).index[0]
    srcs = sorted(counts.loc[lab].sort_values(ascending=False).index[:n_src])
    out = []
    for s in srcs:
        a = pick_in(store, pert[(pert.label == lab) & (pert.source == s)])
        b = pick_in(store, tr[(tr.role == "control") & (tr.source == s)])
        if a is None or b is None:
            raise SystemExit(f"{s}: no crop could be chosen")
        out.append((s, a, b))
    return str(lab), out


def panel(ax, rgb: np.ndarray, title: str | None = None, note: str | None = None, ec: str = "#d8dade"):
    ax.imshow(rgb)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(ec)
        sp.set_linewidth(0.8)
    if title:
        ax.set_title(title, fontsize=FS_SMALL, color=INK, pad=2.5, fontweight="bold")
    if note:
        ax.set_xlabel(note, fontsize=FS_TINY, color=MUTED, labelpad=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-config", default="configs/HP/trials/pvil11_t2_jump_cp.yaml")
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    if "jump" not in a.image_config:
        raise SystemExit("the figure uses JUMP-CP (CC0 1.0) crops only")

    cfg = load_config(str(REPO / a.image_config))
    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    names = list(pre.channels.names)
    dna = names.index(pre.channels.nucleus)
    store = store_of(cfg)

    i = pick_cell(store, store.indices("train"))
    vs = views_of(store, i, cfg, names, dna)
    lo = np.percentile(vs["C"], 1.0, axis=(1, 2), keepdims=True)
    hi = np.percentile(vs["C"], 99.5, axis=(1, 2), keepdims=True)
    row1 = {v: to_rgb(vs[v], lo, hi, names) for v in VIEWS}

    lab, trip = batch_examples(store, cfg, names, dna)
    raw = {}
    for s, ip, ic in trip:
        for key, j in (("pert", ip), ("ctrl", ic)):
            img, nuc, cell, _, nuc_all, cell_all = store.load([j], with_all=True)
            x, m_n, m_c, ma = to_input(img, nuc, cell, cfg.data.input_size, masks_all=(nuc_all, cell_all))
            with torch.no_grad():
                raw[(s, key)] = make_view(x, m_n, m_c, "C", dna, masks_all=ma)[0].numpy()
    pool = np.stack(list(raw.values()))
    blo = np.percentile(pool, 1.0, axis=(0, 2, 3), keepdims=True)[0]
    bhi = np.percentile(pool, 99.5, axis=(0, 2, 3), keepdims=True)[0]

    n = len(trip)
    fig = plt.figure(figsize=(5.4, 3.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 2.26], hspace=0.16)
    g1 = gs[0].subgridspec(1, 5, wspace=0.07)
    first_a = None
    for c, v in enumerate(VIEWS):
        ax = fig.add_subplot(g1[0, c])
        panel(ax, row1[v], v)
        first_a = first_a or ax
    g2 = gs[1].subgridspec(2, n, wspace=0.07, hspace=0.07)
    first_b = None
    for c, (s, _, _) in enumerate(trip):
        for r, key in enumerate(("pert", "ctrl")):
            ax = fig.add_subplot(g2[r, c])
            first_b = first_b or ax
            panel(ax, to_rgb(raw[(s, key)], blo, bhi, names), s.replace("_", " ") if r == 0 else None)
            if c == 0:
                ax.set_ylabel("same compound" if r == 0 else "DMSO control", fontsize=FS_TINY, color=MUTED,
                              labelpad=3)
    first_a.text(-0.17, 1.30, "a", transform=first_a.transAxes, fontsize=9.5, fontweight="bold",
                 color=INK, va="top", ha="left")
    first_b.text(-0.17, 1.17, "b", transform=first_b.transAxes, fontsize=9.5, fontweight="bold",
                 color=INK, va="top", ha="left")
    a.out.mkdir(parents=True, exist_ok=True)
    src = (f"JUMP-CP crop {i} (views) / compound {lab} in "
           + ", ".join(f"{s}:{p}" for s, p, _ in trip) + " (batches)")
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"fig_images.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02,
                    metadata={"Subject": src} if ext == "pdf" else None)
    plt.close(fig)
    print("fig_images.pdf, fig_images.png  from", src)
    print("sources:", {"views_crop": i, "compound": lab,
                    "batches": [{"source": s, "pert_crop": p, "control_crop": c} for s, p, c in trip]})


if __name__ == "__main__":
    main()
