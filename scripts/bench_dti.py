"""Compound-gene interaction benchmark on RxRx3-core. Reported only.

Follows `compound_gene_benchmark` of EFAAR_benchmarking (Apache-2.0): the score is |cosine| between a
compound and a gene profile, targets at or below 1,000 nM are positives, those up to 10,000 nM are left
out, and negatives are sampled from the remaining annotated genes. The CRISPR test plate is not used.

Run: python scripts/bench_dti.py --judge configs/judge/E1_3seed_3ds.yaml --out results/E6/dti
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval import run_info  # noqa: E402
from pvil.eval.postprocess import postprocess, well_mean  # noqa: E402

METHOD_ORDER = ("pvil11", "A1-C", "B2", "B4", "C1", "C2", "OpenPhenom-C", "SubCell-C")
HELD_OUT_PLATE = "4"
ACT_THR, INACT_THR = 1000.0, 10000.0
MIN_NEG, RANDOM_SEED = 20, 42
CACHE_NAME = "rxrx3_core_compound"


def load_truth(path: str, genes: set, compounds: set) -> pd.DataFrame:
    """Interaction annotations restricted to the compounds and genes of the map."""
    t = pd.read_csv(path)
    t = t[t.gene_symbol.astype(str).isin(genes) & t.treatment.astype(str).isin(compounds)]
    return t.assign(gene_symbol=t.gene_symbol.astype(str), treatment=t.treatment.astype(str))


def combined_wells(emb_dir: Path, run: str, comp_cells: pd.DataFrame, conc: dict, cfg) -> tuple[pd.DataFrame, np.ndarray]:
    """Join the gene and compound wells and apply the fixed post-processing to both at once."""
    d = emb_dir / run
    gz = np.load(d / "wells_val.npz")
    gmeta = pd.read_parquet(d / "wells_val.parquet")
    if len(gmeta) != len(gz["X_well"]):
        raise SystemExit(f"{run}: the number of gene wells does not match")
    if bool((gmeta["source"].astype(str) == HELD_OUT_PLATE).any()):
        raise SystemExit(f"{run}: the validation embeddings contain the test plate {HELD_OUT_PLATE}")
    cemb = np.load(d / "cells_compound.npy")
    if len(cemb) != len(comp_cells):
        raise SystemExit(f"{run}: {len(cemb)} compound embeddings for {len(comp_cells)} crops")
    cx, cmeta = well_mean(cemb, comp_cells)
    gm = gmeta.assign(kind="CRISPR")
    cm = cmeta.assign(kind="COMPOUND", concentration=cmeta.well_key.map(conc))
    meta = pd.concat([gm, cm], ignore_index=True)
    meta["batch_dti"] = meta.kind + "_P" + meta.source.astype(str)
    x = np.concatenate([gz["X_well"], cx], axis=0)
    pp = postprocess(x, meta, batch_col="batch_dti", pca_dim=cfg.postprocess.pca_dim,
                     harmony=OmegaConf.to_container(cfg.postprocess.harmony))
    return meta, pp["X_pca_harmony"]


def profiles(meta: pd.DataFrame, x: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean profile per gene and per (compound, concentration), controls excluded."""
    keep = (meta.role == "perturbation").to_numpy()
    m, x = meta[keep].reset_index(drop=True), x[keep]
    g = m.kind.to_numpy() == "CRISPR"
    gene = pd.DataFrame(x[g], index=pd.Index(m.label[g].astype(str), name="gene")).groupby("gene").mean()
    cm = m[~g]
    comp = pd.DataFrame(x[~g], index=pd.MultiIndex.from_arrays(
        [cm.label.astype(str), cm.concentration.astype(float)], names=["treatment", "concentration"]))
    return gene, comp.groupby(level=[0, 1]).mean()


def similarities(comp: pd.DataFrame, gene: pd.DataFrame) -> pd.DataFrame:
    """|cosine| (EFAAR compute_similarities)."""
    a = comp.to_numpy(np.float64); b = gene.to_numpy(np.float64)
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
    b = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-12)
    return pd.DataFrame(np.abs(a @ b.T), index=comp.index, columns=gene.index)


def sample_for_compound(item: pd.DataFrame, pool: set) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(RANDOM_SEED)
    actives = item.loc[item.nM_value <= ACT_THR, "gene_symbol"].unique()
    if len(actives) == 0:
        return np.array([]), np.array([])
    inelig = item.loc[(item.nM_value > ACT_THR) & (item.nM_value <= INACT_THR), "gene_symbol"].unique()
    elig = pool - set(actives) - set(inelig)
    n_neg = max(2 * len(actives), MIN_NEG)
    if len(elig) < n_neg:
        return np.array([]), np.array([])
    negs = rng.choice(sorted(elig), n_neg, replace=False)
    items = np.concatenate([actives, negs])
    return items, np.isin(items, actives).astype(int)


def dti(truth: pd.DataFrame, sim: pd.DataFrame) -> dict:
    """Macro AP and AUC per concentration and for the maximum score, with a random baseline."""
    pool = set(truth.gene_symbol.unique())
    concs = sorted(sim.index.get_level_values("concentration").unique())
    preds: dict = {c: [] for c in concs + ["max"]}
    for comp in sorted(truth.treatment.unique()):
        if comp not in sim.index.get_level_values("treatment"):
            continue
        items, labels = sample_for_compound(truth[truth.treatment == comp], pool)
        if len(items) == 0:
            continue
        rows = sim.loc[comp]
        by_conc = {}
        for c in rows.index:
            s = rows.loc[c, items].to_numpy(np.float64)
            if not np.all(np.isnan(s)):
                preds[c].append((s, labels)); by_conc[c] = s
        if by_conc:
            mx = np.nanmax(np.vstack(list(by_conc.values())), axis=0)
            if not np.all(np.isnan(mx)):
                preds["max"].append((mx, labels))
    rng = np.random.default_rng(RANDOM_SEED)
    out = {}
    for c, ps in preds.items():
        out[str(c)] = _macro(ps)
        out[str(c)]["n_compounds"] = len(ps)
        out[str(c)]["ap_baseline"] = _macro([(rng.random(len(l)), l) for _, l in ps])["average_precision"]
    return out


def _macro(ps: list) -> dict:
    aps, aucs = [], []
    for s, l in ps:
        if len(s) == 0 or not np.any(l):
            continue
        aps.append(average_precision_score(l, s)); aucs.append(roc_auc_score(l, s))
    if not aps:
        return {"average_precision": 0.0, "auc_roc": 0.5}
    return {"average_precision": float(np.mean(aps)), "auc_roc": float(np.mean(aucs))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="configs/judge/E1_3seed_3ds.yaml")
    ap.add_argument("--truth", default="data/raw/efaar_annotations/compound_gene_interactions.csv")
    ap.add_argument("--base-config", default="configs/base_cpbg.yaml")
    ap.add_argument("--out", default="results/E6/dti")
    a = ap.parse_args()

    judge = OmegaConf.load(REPO / a.judge)
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    emb_dir = Path(paths.embeddings_dir)
    cfg = OmegaConf.load(REPO / a.base_config)
    comp_cells = pd.read_parquet(Path(paths.crop_cache_dir) / CACHE_NAME / "cells.parquet")
    pre = OmegaConf.load(REPO / "configs/preprocess/rxrx3_core_compound.yaml")
    md = pd.read_csv(Path(str(pre.raw_root).replace("${oc.env:PVIL_DATA}", str(paths.data_root)))
                     / "metadata_rxrx3_core.csv", low_memory=False)
    conc = dict(zip(md.well_id.astype(str), md.concentration))
    print(f"{len(comp_cells)} compound crops, wells {comp_cells.well_key.nunique()}")

    rows, info_runs = [], {}
    for key in METHOD_ORDER:
        for run in [str(r) for r in judge.runs["rxrx3_core"][key]]:
            meta, x = combined_wells(emb_dir, run, comp_cells, conc, cfg)
            gene, comp = profiles(meta, x)
            truth = load_truth(a.truth, set(gene.index), set(comp.index.get_level_values("treatment")))
            sim = similarities(comp, gene)
            res = dti(truth, sim)
            info_runs[run] = {"n_genes": len(gene), "n_compound_conc": len(comp),
                             "n_pairs": int(len(truth.drop_duplicates(["treatment", "gene_symbol"])))}
            for c, v in res.items():
                rows.append({"method": key, "run": run, "concentration": c, **v})
            mx = res["max"]
            print(f"{key:13s} {run:38s} max AP {mx['average_precision']:.4f} "
                  f"AUC {mx['auc_roc']:.4f} (baseline AP {mx['ap_baseline']:.4f}, compounds {mx['n_compounds']})", flush=True)
    df = pd.DataFrame(rows)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_run.csv", index=False)

    lines = ["# Compound-gene interactions (rxrx3_core, reported only)", "",
             "EFAAR `compound_gene_benchmark`: |cosine|, positives at or below 1,000 nM, 1,000 to 10,000 nM left out, "
             f"max(2 x positives, {MIN_NEG}) negatives, macro average.",
             f"Annotations: EFAAR_benchmarking `compound_gene_interactions.csv` (BindingDB, ChEMBL and patents).",
             f"The CRISPR test plate {HELD_OUT_PLATE} is not used.",
             f"Command: `python scripts/bench_dti.py --judge {a.judge} --out {a.out}`", ""]
    for col, name in (("average_precision", "AP"), ("auc_roc", "AUC")):
        p = df[df.concentration == "max"].pivot_table(index="method", values=[col, "ap_baseline"], aggfunc=["mean", "std"])
        lines += [f"## {name} of the maximum score over concentrations, three seeds, mean ± SD", "", f"| Method | {name} |", "|---|---|"]
        for m in METHOD_ORDER:
            v = df[(df.method == m) & (df.concentration == "max")][col]
            sd = f" ± {v.std():.4f}" if len(v) > 1 else ""
            lines.append(f"| {m} | {v.mean():.4f}{sd} |")
        lines.append("")
    base = df[(df.concentration == "max")].ap_baseline
    lines += [f"AP of a random score on the same labels: {base.mean():.4f} (seed {RANDOM_SEED}).", "",
              "## AP per concentration (three-seed mean)", "", "| Method | " + " | ".join(
                  str(c) for c in sorted(df.concentration.unique(), key=lambda s: (s == "max", s))) + " |",
              "|" + "---|" * (1 + df.concentration.nunique())]
    for m in METHOD_ORDER:
        s = df[df.method == m].groupby("concentration").average_precision.mean()
        lines.append(f"| {m} | " + " | ".join(
            f"{s.get(c, float('nan')):.3f}" for c in sorted(df.concentration.unique(), key=lambda t: (t == "max", t))) + " |")
    lines += ["", "## Runs", "", "| Run | Genes | Compound-concentrations | Pairs |", "|---|---|---|---|"]
    for r, v in info_runs.items():
        lines.append(f"| {r} | {v['n_genes']} | {v['n_compound_conc']} | {v['n_pairs']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(
        {"runs": info_runs, "git_hash": run_info.git_hash(), "judge": a.judge, "truth": a.truth},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out / "summary.md", flush=True)


if __name__ == "__main__":
    main()
