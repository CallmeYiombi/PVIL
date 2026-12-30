"""Figure 2(b): cross-batch R@10 of the N-view model under each input view.

Run: python scripts/make_fig_results.py --figdata results/figdata/heldout_3ds --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DS_ORDER = ("RxRx1", "JUMP-CP", "RxRx3-core")
VIEWS = ("C", "N", "S", "CD", "SD")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d8dade"


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 7.5,
        "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def jload(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def save(fig, out: Path, name: str, src: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = {"Subject": "source: " + "; ".join(src)}
    fig.savefig(out / f"{name}.pdf", metadata={"Subject": meta["Subject"]})
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"{name}.pdf, {name}.png  from {', '.join(src)}")


def despine(ax, keep=("left", "bottom")) -> None:
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def fig_views(fd: Path, out: Path) -> None:
    data = jload(fd / "e2_views.json")
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.65))   # one column (86 mm)
    for ax, ds in zip(axes, DS_ORDER):
        vals = {r["input_view"]: r for r in data["rows"] if r["dataset"] == ds}
        xs = range(len(VIEWS))
        hs = [vals[v]["r10"] for v in VIEWS]
        es = [vals[v]["r10_sd"] or 0 for v in VIEWS]
        cols = [BLUE if v in ("N", "S") else "#b9c6d8" for v in VIEWS]
        ax.bar(xs, hs, width=0.68, color=cols, zorder=2)
        ax.errorbar(xs, hs, yerr=es, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2, zorder=3)
        top = max(h + e for h, e in zip(hs, es))
        for v, x, h, e in zip(VIEWS, xs, hs, es):
            if v in ("N", "S"):
                ax.text(x, h + e + top * 0.04, f"{h:.3f}", ha="center", va="bottom",
                        fontsize=5.6, color=INK)
        ax.set_xticks(list(xs), VIEWS)
        ax.set_ylim(0, top * 1.28)
        ax.set_title(ds, pad=4)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        despine(ax, keep=("left",))
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("R@10 (validation)", fontsize=6.5)
    for ax in axes:
        ax.tick_params(labelsize=6)
        ax.set_title(ax.get_title(), fontsize=7)
    fig.subplots_adjust(wspace=0.42)
    save(fig, out, "fig_views", [str(fd / "e2_views.json")])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdata", type=Path, default=Path("results/figdata/heldout_3ds"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    style()
    fig_views(a.figdata, a.out)


if __name__ == "__main__":
    main()
