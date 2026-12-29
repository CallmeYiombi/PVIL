"""Figure 1: overview of the PVIL model and objective.

The example cell is a JUMP-CP training crop (CC0 1.0), rendered by pvil.data.views; images of the other two
datasets may not be redistributed. The values printed in the figure are read from the config.

Run: python scripts/make_fig_overview.py --out docs/figures/pvil_overview
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch,  # noqa: E402
                                Polygon, Rectangle)
from omegaconf import OmegaConf  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
from pvil.data.dataset import CropStore  # noqa: E402
from pvil.data.views import make_view, to_input  # noqa: E402
from train import load_config  # noqa: E402

BACKBONE_FEATS = {"vit_base_patch16_dinov3.lvd1689m": 768}

INK, MUTED, HAIR = "#1d1f24", "#5f6670", "#c8ccd4"
FROZEN_FC, FROZEN_EC = "#e7eef8", "#7f9ac4"
TRAIN_FC, TRAIN_EC = "#fdeadb", "#df8a31"
LOSS_FC, LOSS_EC = "#efeaf8", "#8d7cbe"
ACCENT, ACCENT_L = "#2b5fad", "#9db9de"
BATCH2 = "#9aa7b8"

FS_TITLE, FS_BOX, FS_SMALL, FS_TINY = 9.5, 8.0, 7.0, 6.3

RGB_FROM = {"R": ("AGP", "Mito"), "G": ("ER", "RNA"), "B": ("DNA",)}


def setup() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "font.size": FS_BOX, "pdf.fonttype": 42, "svg.fonttype": "path"})


def rbox(ax, x, y, w, h, fc="white", ec=INK, lw=0.8, z=2, round_size=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_size}",
                                fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z))


def arrow(ax, p, q, lw=0.8, ms=7.0, color=INK, z=4, ls="-", style="-|>", rad=0.0, shrink=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, shrinkA=shrink, shrinkB=shrink, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}"))


def label(ax, x, y, t, fs=FS_BOX, color=INK, ha="center", va="center", weight="normal", z=6, **kw):
    return ax.text(x, y, t, fontsize=fs, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def text_size(ax, t, fs, **kw):
    """Width and height of a text in data coordinates."""
    r = ax.figure.canvas.get_renderer()
    tmp = ax.text(0, 0, t, fontsize=fs, **kw)
    bb = tmp.get_window_extent(renderer=r)
    tmp.remove()
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform((0, 0)), inv.transform((bb.width, bb.height))
    return abs(x1 - x0), abs(y1 - y0)


def fit_box(ax, cx, cy, t, fs, fc, ec, padx=1.1, pady=0.9, lw=0.9, z=2, round_size=0.6,
            min_w=0.0, min_h=0.0, color=INK, **kw):
    """Draw a box around a text; returns its left, right, bottom and top."""
    tw, th = text_size(ax, t, fs, **kw)
    w, h = max(tw + 2 * padx, min_w), max(th + 2 * pady, min_h)
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=lw, z=z, round_size=round_size)
    label(ax, cx, cy, t, fs, color, **kw)
    return cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2


def dot(ax, x, y, color, r=0.52, z=6, fill=True, lw=0.8):
    ax.add_patch(Circle((x, y), r, fc=color if fill else "white", ec=color, lw=lw, zorder=z))


def snowflake(ax, x, y, r=1.0, color=FROZEN_EC, z=7):
    for a in (90, 30, 150):
        t = np.radians(a)
        dx, dy = r * np.cos(t), r * np.sin(t)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=0.8, zorder=z,
                solid_capstyle="round")
        for sgn in (1, -1):
            px, py = x + sgn * dx * 0.62, y + sgn * dy * 0.62
            for b in (a + 40, a - 40):
                tb = np.radians(b)
                ax.plot([px, px + sgn * 0.34 * r * np.cos(tb)], [py, py + sgn * 0.34 * r * np.sin(tb)],
                        color=color, lw=0.7, zorder=z, solid_capstyle="round")


def flame(ax, x, y, h=1.9, color=TRAIN_EC, z=7):
    w = h * 0.55
    outer = [(x, y + h / 2), (x + w / 2, y + h * 0.02), (x + w * 0.42, y - h / 2),
             (x - w * 0.42, y - h / 2), (x - w / 2, y + h * 0.05)]
    ax.add_patch(Polygon(outer, closed=True, fc=color, ec="none", zorder=z))
    inner = [(x, y + h * 0.12), (x + w * 0.24, y - h * 0.18), (x, y - h * 0.46),
             (x - w * 0.24, y - h * 0.18)]
    ax.add_patch(Polygon(inner, closed=True, fc="#fff3e6", ec="none", zorder=z + 1))


def seg_bar(ax, x, y, dim, unit, h, color, cells):
    w = dim * unit
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="white", lw=0.0, zorder=3))
    for k in range(1, cells):
        xx = x + w * k / cells
        ax.plot([xx, xx], [y, y + h], color="white", lw=0.5, zorder=4)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=0.5, zorder=4))
    return x + w


BACKBONE_NAMES = {"vit_base_patch16_dinov3.lvd1689m": "DINOv3 ViT-B/16"}


def spec(cfg) -> dict:
    pv = cfg.pvil
    assert pv.view_mode == "ccie" and float(pv.lambda_null) == 0 and float(pv.beta) == 0 and float(pv.task_c_weight) == 0
    assert all(float(pv[f"lambda_{k}"]) == 0 for k in ("b", "c", "n", "cat")) and float(pv.lambda_mix) == 1.0
    assert pv.get("view_gate") is None and pv.get("view_pair_n", True)
    assert float(pv.get("lambda_align", 0)) > 0 and pv.get("align_view") == "C" and list(pv.get("align_comps")) == ["c", "n"]
    assert list(cfg.postprocess.steps) == ["l2", "well_mean", "zca_cor_on_controls", "harmony"]
    return {"dc": int(pv.dim_c), "dn": int(pv.dim_n), "db": int(pv.dim_b), "mix": ", ".join(pv.mix_views),
            "bb": BACKBONE_NAMES[cfg.model.backbone], "r": int(cfg.model.lora.r)}


def pick_cell(store, idx: np.ndarray, n_cand: int = 3000, min_centre: float = 0.13, min_nb: float = 0.30,
              bg: tuple[float, float] = (0.20, 0.52), dens: tuple[float, float] = (0.30, 0.55),
              max_dna_out: float = 0.08, max_cut: float = 0.050, seed: int = 0) -> int:
    """Pick a crop whose views differ visibly and whose segmentation leaves little signal outside the masks."""
    d = store.cells.iloc[idx]
    v = store.density[d.crop_index.to_numpy()]
    m = (v >= dens[0]) & (v <= dens[1]) & d.border_ok.to_numpy() & (d.fov_n_cells.to_numpy() >= 10)
    pool = d[m].crop_index.to_numpy()
    if pool.size == 0:
        raise SystemExit("no crop in the density range")
    rng = np.random.default_rng(seed)
    cand = np.sort(rng.choice(pool, min(n_cand, pool.size), replace=False))
    img, _, cell, _, nuc_all, cell_all = store.load(cand, with_all=True)
    cen = cell.float().mean((1, 2)).numpy()
    allc = cell_all.float().mean((1, 2)).numpy()
    back, nb = 1.0 - allc, allc - cen
    x = img.float().mean(1)
    med = x.flatten(1).median(1).values[:, None, None]
    cut = ((~cell_all) & (x > med)).float().mean((1, 2)).numpy()
    bright = x.flatten(1).mean(1).numpy()
    dn = img.float()[:, 0] if not hasattr(store, "dna_index") else img.float()[:, store.dna_index]
    out = (dn * ~nuc_all).sum((1, 2)) / (~nuc_all).sum((1, 2)).clamp(min=1)
    inn = (dn * nuc_all).sum((1, 2)) / nuc_all.sum((1, 2)).clamp(min=1)
    dna_out = (out / inn.clamp(min=1e-6)).numpy()
    ok = ((cen >= min_centre) & (nb >= min_nb) & (back >= bg[0]) & (back <= bg[1])
          & (dna_out <= max_dna_out) & (cut <= max_cut) & (bright >= np.median(bright)))
    if not ok.any():
        ok = (cen >= np.quantile(cen, 0.9)) & (dna_out <= np.quantile(dna_out, 0.25)) & (cut <= max_cut)
    return int(cand[int(np.argmax(np.where(ok, cut, -1.0)))])


def view_images(image_config: str, size: int) -> tuple[dict, dict]:
    """RGB images of the C, N and S views, built by the training code."""
    cfg = load_config(str(REPO / image_config) if not Path(image_config).is_absolute() else image_config)
    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    names = list(pre.channels.names)
    if not set(sum(RGB_FROM.values(), ())) <= set(names):
        raise SystemExit(f"unexpected channel names: {names}")
    val_batch = str(OmegaConf.load(REPO / "configs/splits" / f"{cfg.dataset}.yaml").val_batch)
    store = CropStore(Path(cfg.paths.crop_cache_dir) / cfg.dataset, val_batch=val_batch)
    i = pick_cell(store, store.indices("train"))
    img, nuc, cell, _, nuc_all, cell_all = store.load([i], with_all=True)
    x, m_n, m_c, ma = to_input(img, nuc, cell, size, masks_all=(nuc_all, cell_all))
    dna = names.index(pre.channels.nucleus)
    raw = {}
    with torch.no_grad():
        for v in ("C", "N", "S"):
            raw[v] = make_view(x, m_n, m_c, v, dna, masks_all=ma)[0].numpy()
    lo = np.percentile(raw["C"], 1.0, axis=(1, 2), keepdims=True)
    hi = np.percentile(raw["C"], 99.5, axis=(1, 2), keepdims=True)
    rgb = {}
    for v, a in raw.items():
        z = np.clip((a - lo) / np.maximum(hi - lo, 1e-6), 0, 1) ** 0.9
        rgb[v] = np.stack([np.mean([z[names.index(c)] for c in RGB_FROM[k]], axis=0) for k in "RGB"], -1)
    row = store.cells.loc[store.cells.crop_index == i].iloc[0]
    prov = {"dataset": cfg.dataset, "crop_index": i, "source": str(row.source), "plate": str(row.plate_key),
            "well": str(row.well), "site": int(row.site), "cells_in_fov": int(row.fov_n_cells),
            "n_channels": len(names), "channels": names, "rgb": RGB_FROM}
    return rgb, prov


def glyph_task(ax, cx, cy):
    axx, ayy = cx - 1.8, cy
    dot(ax, axx, ayy, ACCENT, r=1.05, z=7)
    label(ax, axx, ayy - 2.0, "anchor", FS_TINY, MUTED, "center", "top")
    for dx, dy in ((-6.2, 3.3), (-5.8, -3.3)):
        px, py = axx + dx, ayy + dy
        dot(ax, px, py, BATCH2, r=0.9, z=7)
        arrow(ax, (px - 0.28 * dx, py - 0.28 * dy), (px - 0.66 * dx, py - 0.66 * dy),
              color=ACCENT, lw=1.0, ms=7.0)
    label(ax, axx - 5.2, ayy + 4.7, "$+$", FS_BOX, ACCENT)
    for dx, dy in ((8.6, 3.4), (10.4, 0.0), (8.6, -3.4)):
        px, py = axx + dx, ayy + dy
        dot(ax, px, py, MUTED, r=0.9, fill=False, lw=0.9, z=7)
        arrow(ax, (axx + 0.30 * dx, ayy + 0.30 * dy), (axx + 0.68 * dx, ayy + 0.68 * dy),
              color=MUTED, lw=1.0, ms=7.0)
    label(ax, axx + 6.2, ayy + 4.7, "$-$", FS_BOX, MUTED)


def glyph_ccie(ax, cx, cy):
    ox, oy = cx - 9.6, cy - 4.0
    dot(ax, ox, oy, INK, r=0.45, z=7)
    t1, t2 = (ox + 7.6, oy + 7.4), (ox + 11.8, oy + 3.4)
    arrow(ax, (ox, oy), t1, color=ACCENT, lw=1.5, ms=10.0)
    arrow(ax, (ox, oy), t2, color=BATCH2, lw=1.5, ms=10.0)
    label(ax, t1[0] - 0.7, t1[1] + 0.5, "$d^{\\,b_1}$", FS_SMALL, ACCENT, "right", "center")
    label(ax, t2[0] + 0.7, t2[1] - 0.3, "$d^{\\,b_2}$", FS_SMALL, BATCH2, "left", "center")
    arrow(ax, (t1[0] + 0.4, t1[1] - 0.6), (t2[0] - 0.5, t2[1] + 0.8), color=INK, lw=0.8, ms=6.5,
          style="<|-|>", ls=(0, (2.0, 1.5)), rad=-0.4, shrink=0.5)
    label(ax, (t1[0] + t2[0]) / 2 + 1.5, (t1[1] + t2[1]) / 2 + 0.3, "$=$", FS_BOX, INK, z=7,
          bbox=dict(boxstyle="square,pad=0.06", fc=LOSS_FC, ec="none"))
    label(ax, cx + 3.4, cy + 4.3, "$d = z(C) - z(N)$", FS_TINY, MUTED, "left", "center")


def cov_grid(ax, x, y, cell_, color, seed, n=3):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.15, 0.6, size=(n, n))
    a = (a + a.T) / 2
    np.fill_diagonal(a, rng.uniform(0.75, 1.0, size=n))
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((x + c * cell_, y + (n - 1 - r) * cell_), cell_, cell_,
                                   fc=color, alpha=float(a[r, c]), ec="white", lw=0.4, zorder=5))
    ax.add_patch(Rectangle((x, y), n * cell_, n * cell_, fc="none", ec=INK, lw=0.6, zorder=6))
    return x + n * cell_, y + n * cell_


def glyph_coral(ax, cx, cy):
    cell_, n = 1.7, 3
    gw = n * cell_
    xs = (cx - 11.2, cx - 11.2 + gw + 3.4)
    for x, col, seed, name in ((xs[0], ACCENT, 7, "b_1"), (xs[1], BATCH2, 9, "b_2")):
        cov_grid(ax, x, cy - gw / 2 + 0.4, cell_, col, seed, n)
        label(ax, x + gw / 2, cy - gw / 2 - 0.4, f"$\\mathrm{{Cov}}\\;{name}$", FS_TINY, MUTED,
              "center", "top")
    label(ax, xs[0] + gw + 1.7, cy + 0.4, "$-$", FS_BOX, INK)
    label(ax, xs[1] + gw + 1.8, cy + 0.4, "$\\longrightarrow\\;\\, 0$", FS_BOX, INK, "left", "center")


def draw(ax, S: dict, imgs: dict) -> None:
    ymid = 30.7

    s_, ix = 8.4, 4.4
    rows = {"C": 39.4, "N": ymid, "S": 22.0}
    for v, y in rows.items():
        ax.imshow(imgs[v], extent=(ix, ix + s_, y - s_ / 2, y + s_ / 2), origin="upper", zorder=4,
                  interpolation="bilinear")
        ax.add_patch(Rectangle((ix, y - s_ / 2), s_, s_, fc="none", ec="#3a3a3a", lw=0.7, zorder=5))
        label(ax, ix - 0.8, y, v, FS_BOX, INK, "right", "center", "bold")
    label(ax, ix + s_ / 2, 16.2, f"$c \\times {S['size']} \\times {S['size']}$", FS_TINY, MUTED,
          "center", "bottom")

    jv = 15.6
    ax.plot([jv, jv], [rows["S"], rows["C"]], color=INK, lw=0.7, zorder=3, solid_capstyle="round")
    for y in rows.values():
        ax.plot([ix + s_ + 0.5, jv], [y, y], color=INK, lw=0.7, zorder=3, solid_capstyle="round")

    ad_l, ad_r, _, ad_t = fit_box(ax, 22.4, ymid - 0.5, "1$\\times$1\nadapter", FS_SMALL,
                                  TRAIN_FC, TRAIN_EC, padx=1.3, pady=1.6, min_h=7.6,
                                  ha="center", va="center", linespacing=1.3)
    flame(ax, ad_r - 1.3, ad_t - 1.3, 1.8)
    arrow(ax, (jv, ymid), (ad_l - 0.3, ymid), lw=0.8, ms=7.0)

    names = ("Block$_1$", "$\\cdots$", "Block$_N$")
    tag = f"LoRA $r\\!=\\!{S['r']}$"
    tw = max(text_size(ax, t, FS_SMALL)[0] for t in names if t != "$\\cdots$")
    tagw = text_size(ax, tag, FS_TINY)[0]
    bw = max(tw, tagw) + 1.6
    bgap, pad = 1.7, 1.5
    inner = len(names) * bw + (len(names) - 1) * bgap
    bb0 = ad_r + 6.8
    bb1 = bb0 + inner + 2 * pad
    bb_bot, bb_top = ymid - 8.1, ymid + 7.3
    rbox(ax, bb0, bb_bot, bb1 - bb0, bb_top - bb_bot, fc=FROZEN_FC, ec=FROZEN_EC, lw=0.9, z=2,
         round_size=0.9)
    snowflake(ax, bb0 + 2.1, bb_top - 1.9, 1.05)
    label(ax, (bb0 + bb1) / 2 + 1.0, bb_top - 1.9, S["bb"], FS_BOX, INK, "center", "center", "bold")
    for k, name in enumerate(names):
        cx = bb0 + pad + bw / 2 + k * (bw + bgap)
        if name == "$\\cdots$":
            label(ax, cx, ymid - 1.2, name, FS_BOX, MUTED)
            continue
        rbox(ax, cx - bw / 2, ymid - 5.0, bw, 8.6, fc="white", ec=FROZEN_EC, lw=0.7, z=3, round_size=0.5)
        label(ax, cx, ymid + 1.2, name, FS_SMALL, INK)
        rbox(ax, cx - tagw / 2 - 0.5, ymid - 4.1, tagw + 1.0, 2.5, fc=TRAIN_FC, ec=TRAIN_EC, lw=0.7,
             z=4, round_size=0.4)
        label(ax, cx, ymid - 2.85, tag, FS_TINY, INK)
    arrow(ax, (ad_r + 0.3, ymid), (bb0 - 0.3, ymid), lw=0.8, ms=7.0)
    label(ax, (ad_r + bb0) / 2, ymid + 0.9, f"${S['adapt']} \\times {S['size']}^2$", 6.0, MUTED,
          "center", "bottom")

    hd_l, hd_r, _, hd_t = fit_box(ax, bb1 + 10.8, ymid - 0.5, "GeGLU\nsplit head", FS_SMALL,
                                  TRAIN_FC, TRAIN_EC, padx=1.3, pady=1.6, min_h=7.6,
                                  ha="center", va="center", linespacing=1.3)
    flame(ax, hd_r - 1.3, hd_t - 1.3, 1.8)
    arrow(ax, (bb1 + 0.3, ymid), (hd_l - 0.3, ymid), lw=0.8, ms=7.0)
    label(ax, (bb1 + hd_l) / 2, ymid + 0.9, f"CLS ${S['feat']}$", 6.0, MUTED, "center", "bottom")

    bx, unit, bh = hd_r + 2.9, 0.09, 2.8
    x, span = bx, {}
    for sym, d, col, cells, gap in (("z_c", S["dc"], ACCENT, 6, 0.0), ("z_n", S["dn"], ACCENT_L, 4, 0.0)):
        x += gap
        x0 = x
        x = seg_bar(ax, x, ymid - bh / 2, d, unit, bh, col, cells)
        span[sym] = (x0, x)
    arrow(ax, (hd_r + 0.3, ymid), (bx - 0.3, ymid), lw=0.8, ms=7.0)
    for sym, d, fs, col in (("z_c", S["dc"], FS_SMALL, INK), ("z_n", S["dn"], FS_SMALL, INK)):
        x0, x1 = span[sym]
        label(ax, (x0 + x1) / 2, ymid + bh / 2 + 0.6, f"${sym[0]}_{sym[2]}$  {d}", fs, col,
              "center", "bottom")

    br0, br1 = span["z_c"][0], span["z_n"][1]
    yb = ymid - bh / 2 - 1.0
    ax.plot([br0, br0, br1, br1], [yb + 0.6, yb, yb, yb + 0.6], color=INK, lw=0.7, zorder=3)
    label(ax, (br0 + br1) / 2, yb - 0.7, f"$[z_c ; z_n]$  {S['dc'] + S['dn']}-d", FS_TINY, INK,
          "center", "top")

    gw, gy0, gy1 = 30.4, 3.4, 15.0
    centres = (17.6, 50.0, 82.4)
    spine = 17.0
    xc = (br0 + br1) / 2
    ax.plot([xc, xc], [yb - 2.6, spine], color=INK, lw=0.7, zorder=3)
    ax.plot([centres[0], xc], [spine, spine], color=INK, lw=0.7, zorder=3, solid_capstyle="round")
    for cx, sym, glyph in ((centres[0], "$L_{\\mathrm{task}}^{\\mathrm{mix}}$", glyph_task),
                           (centres[1], "$L_{\\mathrm{ccie}}$", glyph_ccie),
                           (centres[2], "CORAL", glyph_coral)):
        arrow(ax, (cx, spine), (cx, gy1 + 0.3), lw=0.8, ms=7.0)
        rbox(ax, cx - gw / 2, gy0, gw, gy1 - gy0, fc=LOSS_FC, ec=LOSS_EC, lw=0.8, z=2, round_size=0.9)
        label(ax, cx - gw / 2 + 1.4, gy1 - 1.6, sym, FS_BOX, INK, "left", "center")
        glyph(ax, cx, (gy0 + gy1) / 2 - 0.8)

    label(ax, 38.0, 1.3, "$L \\;=\\; L_{\\mathrm{task}}^{\\mathrm{mix}} \\;+\\; "
                         "\\lambda_{\\mathrm{view}}\\, L_{\\mathrm{ccie}} \\;+\\; "
                         "\\lambda_{\\mathrm{align}}\\, \\mathrm{CORAL}([z_c;z_n],\\, b)$",
          FS_BOX, INK, "center", "center")

    snowflake(ax, 76.0, 1.3, 1.0)
    label(ax, 77.6, 1.3, "frozen", FS_TINY, MUTED, "left", "center")
    flame(ax, 87.4, 1.3, 1.8)
    label(ax, 88.8, 1.3, "trained", FS_TINY, MUTED, "left", "center")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/HP/trials/pvil11_t3_rxrx1.yaml")
    ap.add_argument("--image-config", default="configs/HP/trials/pvil11_t2_jump_cp.yaml")
    ap.add_argument("--out", default="docs/figures/pvil_overview")
    a = ap.parse_args()
    if "jump" not in a.image_config:
        raise SystemExit("only JUMP-CP images may appear in the figure")
    cfg = load_config(str(REPO / a.config) if not Path(a.config).is_absolute() else a.config)
    S = spec(cfg)
    S["size"] = int(cfg.data.input_size)
    S["adapt"] = int(cfg.model.channel_adapter.out_channels)
    S["feat"] = BACKBONE_FEATS[cfg.model.backbone]
    imgs, prov = view_images(a.image_config, S["size"])
    print("example crop:", prov)
    setup()
    W, H, width_in = 100.0, 44.5, 6.8
    fig = plt.figure(figsize=(width_in, width_in * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    draw(ax, S, imgs)
    out = REPO / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(f"{out}.{ext}", facecolor="white", **kw)
        print("saved", f"{out}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
