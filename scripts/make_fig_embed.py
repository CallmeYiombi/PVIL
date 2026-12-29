"""Qualitative figure: a UMAP map of the embeddings of the held-out retrieval task.

The fixed post-processing output of the judged run (X_pca_harmony of wells.npz) goes into UMAP as it
is; nothing is embedded again.
The perturbations to highlight follow a rule, the top n by the mean R@10 of the two methods with ties
broken by name, and are not chosen by hand.
The coordinates are stored in <figdata>/embed_umap_<dataset>.npz and reused when the figure is drawn
again; --force recomputes them.

Run: source scripts/env.sh && PVIL_OPEN_TEST=1 python scripts/make_fig_embed.py \
        --dataset rxrx1 --seed-index 1 --out docs/figures
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from make_fig_results import AQUA, BLUE, GRID, INK, INK2, ORANGE, despine, style  # noqa: E402

DS_TEX = {"rxrx1": "RxRx1", "jump_cp": "JUMP-CP", "rxrx3_core": "RxRx3-core"}
HILITE = (BLUE, ORANGE, AQUA)


def per_pert_r10(runs: list[str]) -> pd.Series:
    d = pd.concat([pd.read_csv(REPO / "results" / r / "per_perturbation.csv") for r in runs])
    d = d[(d.stage == "post_harmony") & d["R@10"].notna()]
    return d.groupby("label")["R@10"].mean()


def pick_labels(judge, ds: str, n: int) -> list[str]:
    """The top n perturbations by the mean R@10 of the two methods, a symmetric rule that favours neither."""
    a = per_pert_r10([str(r) for r in judge.runs[ds][str(judge.pvil)]])
    b = per_pert_r10([str(r) for r in judge.runs[ds][str(judge.control)]])
    t = pd.concat({"pvil": a, "control": b}, axis=1).dropna()
    t["mean"] = (t.pvil + t.control) / 2
    return list(t.sort_values(["mean"], ascending=False).sort_index(kind="stable")
                .sort_values("mean", ascending=False, kind="stable").index[:n])


def embed(x: np.ndarray, seed: int = 0) -> np.ndarray:
    import umap
    return umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=seed).fit_transform(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="configs/judge/E1_3seed_3ds.yaml")
    ap.add_argument("--dataset", default="rxrx1")
    ap.add_argument("--seed-index", type=int, default=1, help="which run of the judge list to map")
    ap.add_argument("--n-labels", type=int, default=3)
    ap.add_argument("--figdata", type=Path, default=Path("results/figdata/heldout_3ds"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.environ.get("PVIL_OPEN_TEST") != "1":
        raise SystemExit("this reads the held-out embeddings; run it with PVIL_OPEN_TEST=1 once the test is unsealed")

    judge = OmegaConf.load(REPO / a.judge)
    emb_dir = Path(OmegaConf.load(REPO / "configs/paths.yaml").embeddings_dir)
    runs = {"PVIL": str(judge.runs[a.dataset][str(judge.pvil)][a.seed_index]),
            "control": str(judge.runs[a.dataset][str(judge.control)][a.seed_index])}
    labels = pick_labels(judge, a.dataset, a.n_labels)

    cache = REPO / a.figdata / f"embed_umap_{a.dataset}.npz"
    if cache.exists() and not a.force:
        z = np.load(cache, allow_pickle=True)
        xy = {k: z[k] for k in runs}
        meta = pd.read_parquet(emb_dir / runs["PVIL"] / "wells.parquet")
    else:
        xy = {}
        for name, run in runs.items():
            x = np.load(emb_dir / run / "wells.npz")["X_pca_harmony"]
            xy[name] = embed(x)
            print(f"UMAP {name} {run} {x.shape}")
        meta = pd.read_parquet(emb_dir / runs["PVIL"] / "wells.parquet")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **xy)

    held = meta.is_heldout_batch.to_numpy()
    lab = meta.label.to_numpy()
    style()
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.75))
    for ax, name in zip(axes, ("control", "PVIL")):
        p = xy[name]
        ax.scatter(p[:, 0], p[:, 1], s=1.6, c="#dfe3e8", linewidths=0, zorder=1, rasterized=True)
        for c, L in zip(HILITE, labels):
            m = lab == L
            ax.scatter(p[m & ~held, 0], p[m & ~held, 1], s=9, c=c, linewidths=0, alpha=0.9, zorder=2)
            ax.scatter(p[m & held, 0], p[m & held, 1], s=34, c=c, marker="*", edgecolors=INK,
                       linewidths=0.5, zorder=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, pad=4)
        despine(ax, keep=())
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
    handles = [Line2D([], [], ls="", marker="o", ms=3.4, mfc="#dfe3e8", mec="none", label="all wells"),
               Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK2, mec="none",
                      label=f"{a.n_labels} perturbations, gallery batches"),
               Line2D([], [], ls="", marker="*", ms=6.5, mfc=INK2, mec=INK, mew=0.5,
                      label="the same perturbations, held-out batch")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.09), ncol=3,
               handletextpad=0.3, columnspacing=1.1)
    fig.subplots_adjust(wspace=0.08)
    a.out.mkdir(parents=True, exist_ok=True)
    src = f"{{{runs['control']}, {runs['PVIL']}}}/wells.npz; labels={labels}"
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"fig_embed.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02,
                    metadata={"Subject": src} if ext == "pdf" else None)
    plt.close(fig)
    print("fig_embed.pdf, fig_embed.png  from", src)
    print(json.dumps({"dataset": DS_TEX[a.dataset], "runs": runs, "labels": labels,
                      "n_wells": int(len(meta)), "n_heldout_wells": int(held.sum())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
