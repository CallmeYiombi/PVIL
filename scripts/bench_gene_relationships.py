"""Recall of known gene relationships and shared-target compound pairs. Reported only.

Follows `known_relationship_benchmark` of EFAAR_benchmarking (Apache-2.0) on the validation-protocol
embeddings (wells_val.npz). The annotation files are not redistributed; CORUM and SIGNOR are CC BY-NC 4.0.

Run: python scripts/bench_gene_relationships.py --dataset rxrx3_core --out results/E6/gene_relationships
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval import run_info  # noqa: E402

GENE_SOURCES = ("CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB")
TARGET_SOURCE = "SharedTarget"
THRS = ((0.05, 0.95), (0.1, 0.9))
MIN_PAIRS = 20
METHOD_ORDER = ("pvil11", "A1-C", "B2", "B4", "C1", "C2", "OpenPhenom-C", "SubCell-C")


HELD_OUT = {"rxrx3_core": "4", "rxrx1": "HEPG2-07", "jump_cp": "source_4"}


def shared_target_pairs(path: str, labels: set) -> pd.DataFrame:
    """Compound pairs that share at least one annotated target in JUMP-Target-2."""
    t = pd.read_csv(path, sep="\t")
    t = t[(t.pert_type == "trt")].dropna(subset=["target_list"])
    tg = {k: set(str(v).split("|")) for k, v in t.groupby("InChIKey").target_list.first().items() if k in labels}
    keys = sorted(tg)
    out = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if tg[a] & tg[b]]
    return pd.DataFrame(out, columns=["entity1", "entity2"])


def gene_profiles(emb_dir: Path, run: str, dataset: str, gene_map: dict | None) -> tuple[list[str], np.ndarray]:
    """Mean post-Harmony profile per gene or compound from the validation embeddings, controls excluded."""
    d = emb_dir / run
    x = np.load(d / "wells_val.npz")["X_pca_harmony"]
    meta = pd.read_parquet(d / "wells_val.parquet")
    if len(meta) != len(x):
        raise SystemExit(f"{run}: {len(meta)} wells in the table, {len(x)} in the embeddings")
    if bool((meta["source"].astype(str) == HELD_OUT[dataset]).any()):
        raise SystemExit(f"{run}: the validation embeddings contain the test batch {HELD_OUT[dataset]}")
    keep = meta["role"].to_numpy() == "perturbation"
    meta, x = meta[keep], x[keep]
    lab = meta["label"].to_numpy()
    if gene_map is not None:
        sel = np.array([str(v) in gene_map for v in lab])
        lab, x = np.array([gene_map[str(v)] for v in lab[sel]]), x[sel]
    g = pd.DataFrame(x, index=pd.Index(lab, name="gene")).groupby("gene").mean()
    return list(g.index), g.to_numpy(dtype=np.float64)


def recall(genes: list[str], prof: np.ndarray, pairs: pd.DataFrame) -> dict:
    """Share of the known pairs whose cosine lies in either tail of the all-pairs distribution."""
    z = prof / np.linalg.norm(prof, axis=1, keepdims=True).clip(1e-12)
    cs = z @ z.T
    iu = np.triu_indices(len(genes), k=1)
    null = np.sort(cs[iu])
    idx = {g: i for i, g in enumerate(genes)}
    q = pairs[pairs.entity1.isin(idx) & pairs.entity2.isin(idx)]
    q = q[q.entity1 != q.entity2]
    key = q.apply(lambda r: tuple(sorted((r.entity1, r.entity2))), axis=1) if len(q) else pd.Series(dtype=object)
    q = q[~key.duplicated().to_numpy()] if len(q) else q
    if len(q) < MIN_PAIRS:
        return {"n_pairs": int(len(q)), **{f"recall_{a}_{b}": None for a, b in THRS}}
    v = cs[[idx[a] for a in q.entity1], [idx[b] for b in q.entity2]]
    pct = np.searchsorted(null, v, side="left") / len(null)
    out = {"n_pairs": int(len(q))}
    for lo, hi in THRS:
        out[f"recall_{lo}_{hi}"] = float(np.mean((pct <= lo) | (pct >= hi)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="configs/judge/E1_3seed_3ds.yaml")
    ap.add_argument("--dataset", default="rxrx3_core", choices=sorted(HELD_OUT))
    ap.add_argument("--gene-map", default=None, help="label to gene symbol CSV, needed for RxRx1; only the IMPA entries are used")
    ap.add_argument("--annotations", default="data/raw/efaar_annotations",
                    help="EFAAR benchmark_annotations folder")
    ap.add_argument("--target-annotations",
                    default="data/raw/jump_target/JUMP-Target-2_compound_metadata.tsv",
                    help="JUMP-Target-2 compound metadata")
    ap.add_argument("--out", default="results/E6/rxrx3_core")
    a = ap.parse_args()

    judge = OmegaConf.load(REPO / a.judge)
    emb_dir = Path(OmegaConf.load(REPO / "configs/paths.yaml").embeddings_dir)
    gene_map = None
    if a.gene_map:
        gm = pd.read_csv(a.gene_map)
        if "source" in gm:
            gm = gm[gm.source == "IMPA"]
        gm = gm.iloc[:, :2].dropna()
        gene_map = dict(zip(gm.iloc[:, 0].astype(str), gm.iloc[:, 1].astype(str)))
        print(f"{len(gene_map)} labels mapped to genes ({a.gene_map})")
    rows, n_genes, ann, SOURCES = [], {}, None, ()
    for key in METHOD_ORDER:
        for run in [str(r) for r in judge.runs[a.dataset][key]]:
            genes, prof = gene_profiles(emb_dir, run, a.dataset, gene_map)
            if ann is None:
                ann = ({TARGET_SOURCE: shared_target_pairs(a.target_annotations, set(genes))}
                       if a.dataset == "jump_cp"
                       else {s: pd.read_csv(Path(a.annotations) / f"{s}.txt") for s in GENE_SOURCES})
                SOURCES = tuple(ann)
                print(f"annotations {a.dataset}: " + ", ".join(f"{s} {len(ann[s])} pairs" for s in SOURCES))
            n_genes[run] = len(genes)
            for s in SOURCES:
                rows.append({"method": key, "run": run, "source": s, **recall(genes, prof, ann[s])})
            col = f"recall_{THRS[0][0]}_{THRS[0][1]}"
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            print(f"{key:13s} {run:38s} genes {len(genes)} "
                  + " ".join(f"{s} {fmt(rows[-len(SOURCES) + i][col])}" for i, s in enumerate(SOURCES)), flush=True)
    df = pd.DataFrame(rows)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_run.csv", index=False)

    lines = [f"# {'Shared-target compound' if a.dataset == 'jump_cp' else 'Gene-relationship'} recall ({a.dataset}, validation embeddings, reported only)", "",
             f"EFAAR `known_relationship_benchmark`; the test batch ({HELD_OUT[a.dataset]}) is not used.",
             ("Annotations: JUMP-Target-2 `compound_metadata.tsv` (jump-cellpainting/JUMP-Target, MIT)." if a.dataset == "jump_cp" else
              "Annotations: EFAAR_benchmarking `benchmark_annotations/` (CORUM and SIGNOR CC BY-NC 4.0, HuMAP and StringDB CC BY 4.0, Reactome CC0 1.0)."),
             f"Command: `python scripts/bench_gene_relationships.py --judge {a.judge} --out {a.out}`", ""]
    for lo, hi in THRS:
        col = f"recall_{lo}_{hi}"
        p = df.pivot_table(index="method", columns="source", values=col, aggfunc=["mean", "std"])
        lines += [f"## Recall (lower {lo:.0%} and upper {1 - hi:.0%} tails), three seeds, mean ± SD", "",
                  f"Expected value without any relationship signal: {lo + (1 - hi):.2f}.", "",
                  "| Method | " + " | ".join(SOURCES) + " | Mean |", "|---" * (len(SOURCES) + 2) + "|"]
        for m in METHOD_ORDER:
            have = [s for s in SOURCES if ("mean", s) in p.columns]
            cells = [f"{p[('mean', s)][m]:.4f} ± {p[('std', s)][m]:.4f}" if s in have else "n/a" for s in SOURCES]
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {np.mean([p[('mean', s)][m] for s in have]):.4f} |")
        lines.append("")
    np_ = df.groupby("source").n_pairs.first().to_dict()
    lines += ["## Pairs", "", "| Source | Pairs |", "|---|---|",
              *[f"| {s} | {np_[s]} |" for s in SOURCES], "",
              f"{'Compounds' if a.dataset == 'jump_cp' else 'Genes'} in the map: {sorted(set(n_genes.values()))}", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    run_info.save(out, run_info.collect())
    print("wrote", out / "summary.md")


if __name__ == "__main__":
    main()
