"""RxRx3-core batch-key diagnostic. Reported only; no verdict or selection uses it.

The batch key is the plate number inside a CRISPR experiment, so a cross-batch query can be answered from
its own experiment. For each run this measures R@10 on the standard gallery, R@10 with the wells of the
query's experiment removed, and the share of first hits that come from the same experiment, next to
baselines that carry no gene information.

Run: PVIL_OPEN_TEST=1 python scripts/diag_rxrx3_batchkey.py --config configs/judge/E1_3seed_3ds.yaml \
         --split heldout --out results/E1judge/heldout_3ds/batchkey
Output: <out>/batchkey.json, <out>/summary.md, <out>/per_run/<method>_s<k>.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval.metrics import cross_batch_recall  # noqa: E402

DS, K = "rxrx3_core", 10
SFX = {"val": "_val", "heldout": "", "mockheldout": "_mockheldout"}
NOEXP_METRIC = 10


def experiment_of(meta: pd.DataFrame) -> np.ndarray:
    return meta.plate_key.astype(str).str.rsplit("_", n=1).str[0].to_numpy()


def twin_structure(expt, lab, treat):
    """Group the experiments that hold the same genes: group index, the other members, and the groups."""
    sets = pd.Series(lab[treat]).groupby(expt[treat]).apply(frozenset)
    groups: dict = {}
    for e, s in sets.items():
        groups.setdefault(s, []).append(e)
    gid = {e: i for i, es in enumerate(sorted(groups.values(), key=sorted)) for e in es}
    twin = {e: [x for x in es if x != e] for es in groups.values() for e in es}
    return gid, twin, groups


def topk_first_hit(S, qlab, glab, k=K):
    top = np.argpartition(-S, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(top, np.take_along_axis(S, top, 1).argsort(1)[:, ::-1], 1)
    match = glab[top] == qlab[:, None]
    hit = match.any(1)
    return hit, np.where(hit, top[np.arange(len(top)), match.argmax(1)], -1)


def macro(v, lab):
    return float(pd.Series(np.asarray(v, float)).groupby(lab).mean().mean())


def unit(X):
    X = np.asarray(X, np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)


def nulls(meta: pd.DataFrame) -> dict:
    """Embeddings without gene information: experiment one-hot, experiment-pair one-hot, and random."""
    treat = (meta.role != "control").to_numpy()
    expt, lab = experiment_of(meta), meta.label.to_numpy()
    gid, _, groups = twin_structure(expt, lab, treat)
    epg = pd.Series(expt[treat]).groupby(lab[treat]).nunique()
    out = {"n_experiments": int(len(set(expt))),
           "genes_per_experiment_mean": float(pd.Series(lab[treat]).groupby(expt[treat]).nunique().mean()),
           "experiments_per_gene": {int(k): int(v) for k, v in epg.value_counts().sort_index().items()},
           "twin_group_sizes": {int(k): int(v) for k, v in pd.Series([len(v) for v in groups.values()]).value_counts().items()}}
    codes = pd.Categorical(expt).codes
    r = [cross_batch_recall(unit(np.eye(codes.max() + 1)[codes] + 1e-3 * np.random.default_rng(s).standard_normal(
        (len(meta), codes.max() + 1))), meta, [1, 10], allow_test=True)[0] for s in range(5)]
    out |= {"exp_id_R@1": [float(np.mean([x["R@1"] for x in r])), float(np.std([x["R@1"] for x in r]))],
            "exp_id_R@10": [float(np.mean([x["R@10"] for x in r])), float(np.std([x["R@10"] for x in r]))]}
    tw = np.array([gid.get(e, -1) for e in expt])
    assert (tw >= 0).all(), "an experiment without a gene group"
    qm, gm = treat & meta.is_heldout_batch.to_numpy(), treat & ~meta.is_heldout_batch.to_numpy()
    ql, gl, qe, ge = lab[qm], lab[gm], expt[qm], expt[gm]
    n_pos = pd.Series(gl).value_counts().reindex(ql).fillna(0).to_numpy()
    n_same = pd.Series(1, index=pd.MultiIndex.from_arrays([ge, gl])).groupby(level=[0, 1]).size()
    keep = n_pos - np.array([n_same.get((e, l), 0) for e, l in zip(qe, ql)]) > 0
    vals = []
    for s in range(3):
        X = unit(np.eye(tw.max() + 1)[tw] + 1e-3 * np.random.default_rng(s).standard_normal((len(meta), tw.max() + 1)))
        S = X[qm] @ X[gm].T
        S[qe[:, None] == ge[None, :]] = -np.inf
        vals.append(macro(topk_first_hit(S, ql, gl)[0][keep], ql[keep]))
        del S
    out["twin_id_R@10_no_same_exp"] = [float(np.mean(vals)), float(np.std(vals))]
    rnd, _ = cross_batch_recall(unit(np.random.default_rng(0).standard_normal((len(meta), 128))), meta, [1, 10], allow_test=True)
    out |= {"random_R@1": rnd["R@1"], "random_R@10": rnd["R@10"]}
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def _judge():
    spec = importlib.util.spec_from_file_location("judge_e1", REPO / "scripts/judge_e1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_split(rel: str, split: str):
    """Well embeddings of one run of the judge config."""
    d = Path(PATHS.embeddings_dir) / rel
    return np.load(d / f"wells{SFX[split]}.npz"), pd.read_parquet(d / f"wells{SFX[split]}.parquet")


def cross_exp_keep(ql, gl, qe, ge) -> np.ndarray:
    """Queries with at least one correct gallery well in another experiment."""
    n_pos = pd.Series(gl).value_counts().reindex(ql).fillna(0).to_numpy()
    n_same = pd.Series(1, index=pd.MultiIndex.from_arrays([ge, gl])).groupby(level=[0, 1]).size()
    return n_pos - np.array([n_same.get((e, l), 0) for e, l in zip(qe, ql)]) > 0


def noexp_scores(z, meta: pd.DataFrame, ref_metrics: dict | None, what: str) -> tuple[dict, pd.DataFrame]:
    """Summary of one run and its per-perturbation R@10 without the same experiment."""
    treat = (meta.role != "control").to_numpy()
    qm, gm = treat & meta.is_heldout_batch.to_numpy(), treat & ~meta.is_heldout_batch.to_numpy()
    expt, lab = experiment_of(meta), meta.label.to_numpy()
    qi, gi = np.where(qm)[0], np.where(gm)[0]
    ql, gl, qe, ge = lab[qi], lab[gi], expt[qi], expt[gi]
    keep = cross_exp_keep(ql, gl, qe, ge)
    r = {"n_query": int(len(qi)), "n_query_cross_exp": int(keep.sum()), "n_pert_cross_exp": int(len(set(ql[keep])))}
    per = []
    for stage, key in (("pre", "X_pca"), ("post", "X_pca_harmony")):
        X = unit(z[key])
        std, _ = cross_batch_recall(X, meta, [K], allow_test=True)
        if ref_metrics is not None:
            want = ref_metrics[f"{stage}_harmony"]["recall"][f"R@{K}"]
            if abs(std[f"R@{K}"] - want) > 2e-4:
                raise SystemExit(f"{what} {stage}: standard R@10 {std[f'R@{K}']:.5f} differs from the metrics file {want:.5f}")
        S = X[qi] @ X[gi].T
        hit, first = topk_first_hit(S, ql, gl)
        r[f"{stage}_R@10_std"] = float(std[f"R@{K}"])
        r[f"{stage}_first_hit_same_exp"] = float((ge[np.maximum(first, 0)] == qe)[hit].mean())
        S[qe[:, None] == ge[None, :]] = -np.inf
        h2, _ = topk_first_hit(S, ql, gl)
        del S
        s = pd.Series(h2[keep].astype(float)).groupby(ql[keep]).mean()
        r[f"{stage}_R@10_no_same_exp"] = float(s.mean())
        per.append(pd.DataFrame({"stage": f"{stage}_harmony", "label": s.index.to_numpy(), "R@10_no_same_exp": s.to_numpy()}))
    return r, pd.concat(per, ignore_index=True)


def run_list(cfg: dict, override: str | None) -> list[dict]:
    """Runs of the config, or the NAME=REL,... override."""
    out = []
    if override:
        for item in override.split(","):
            m, rel = item.split("=", 1)
            out.append({"name": f"{m} s{int(rel.rsplit('seed', 1)[1])}", "method": m, "seed": int(rel.rsplit("seed", 1)[1]),
                        "rel": rel, "judged": True})
        return out
    for m, rels in cfg["runs"][DS].items():
        if rels is None:
            raise SystemExit(f"{DS} {m}: no run path")
        out += [{"name": f"{m} s{k}", "method": m, "seed": k, "rel": rel, "judged": True} for k, rel in zip(cfg["seeds"], rels)]
    for m, rel in (cfg.get("reference") or {}).get(DS, {}).items():
        out.append({"name": m, "method": m, "seed": 0, "rel": rel, "judged": False})
    return out


def config_mode(a) -> None:
    J = _judge()
    cfg = J.load_config(a.config)
    if a.split == "heldout" and os.environ.get("PVIL_OPEN_TEST") != "1":
        raise SystemExit("--split heldout needs PVIL_OPEN_TEST=1")
    out = REPO / a.out
    (out / "per_run").mkdir(parents=True, exist_ok=True)
    runs, per = [], {}
    for r in run_list(cfg, a.runs):
        mf = REPO / "results" / r["rel"] / f"metrics{SFX[a.split]}.json"
        if not mf.exists():
            print(f"incomplete: {r['name']} ({mf} is missing)", flush=True)
            runs.append(r | {"done": False})
            continue
        m = json.loads(mf.read_text())
        if m.get("dataset") != DS or m.get("eval_split") != a.split or m.get("seed") != r["seed"]:
            raise SystemExit(f"{mf}: dataset, eval_split or seed is not ({DS}, {a.split}, {r['seed']})")
        z, meta = load_split(r["rel"], a.split)
        s, pp = noexp_scores(z, meta, m["metrics"], r["name"])
        pp.to_csv(out / "per_run" / f"{r['name'].replace(' ', '_')}.csv", index=False)
        per[r["name"]] = pp
        runs.append(r | {"done": True} | s)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in runs[-1].items()}, ensure_ascii=False),
              flush=True)
    base = next((r for r in runs if r["done"] and r["method"] == "A1-C" and r["seed"] == 0), None) \
        or next((r for r in runs if r["done"]), None)
    if base is None:
        raise SystemExit("no finished run")
    nl = nulls(load_split(base["rel"], a.split)[1]) | {"well_table": base["rel"]}
    keys = [f"{st}_{k}" for st in ("post", "pre") for k in ("R@10_std", "R@10_no_same_exp", "first_hit_same_exp")]
    by_m: dict[str, list[dict]] = {}
    for r in runs:
        if r["judged"]:
            by_m.setdefault(r["method"], []).append(r)
    table = {m: ({k: J.mean_sd([x[k] for x in rr]) for k in keys} if all(x["done"] for x in rr) else None)
             for m, rr in by_m.items()}
    ci, bs, pv = {}, cfg["bootstrap"], cfg["pvil"]
    full = {m: rr for m, rr in by_m.items() if len(rr) == len(cfg["seeds"]) and all(x["done"] for x in rr)}
    if pv in full and len(full) > 1:
        series = {m: [per[x["name"]].query("stage == 'post_harmony'").set_index("label")["R@10_no_same_exp"] for x in rr]
                  for m, rr in full.items()}
        X, units = J.unit_matrix(series, f"{DS} R@10 without the same experiment")
        pt = {m: J.point(A) for m, A in X.items()}
        boot = J.hier_boot(X, int(bs["n_boot"]), [int(bs["rng_seed"]), J.DATASET_ID[DS], NOEXP_METRIC])
        ci = {m: J.sup_ci(boot, pt, pv, m, float(bs["ci"])) for m in full if m != pv}
        ci["_n_units"] = len(units)
    res = {"split": a.split, "config": a.config, "runs": runs, "table": table, "pvil_minus": ci, "nulls": nl}
    (out / "batchkey.json").write_text(json.dumps(J.jsonable(res), indent=1, ensure_ascii=False) + "\n")
    (out / "summary.md").write_text(config_summary(res, a, cfg))
    print(f"wrote {out / 'summary.md'}")


def _ms(v, nd=4):
    if v is None:
        return "incomplete"
    return f"{v['mean']:.{nd}f}" + ("" if np.isnan(v["sd"]) else f" ± {v['sd']:.{nd}f}")


def config_summary(res: dict, a, cfg: dict) -> str:
    cmd = f"python scripts/diag_rxrx3_batchkey.py --config {a.config} --split {a.split} --out {a.out}" + (f" --runs {a.runs}" if a.runs else "")
    first = next((r for r in res["runs"] if r["done"]), {})
    cols = ("R@10_std", "R@10_no_same_exp", "first_hit_same_exp")
    head = "Standard R@10 | R@10 without the same experiment | First hit in the same experiment"
    L = [f"# RxRx3-core batch-key diagnostic ({a.split}, P-strict)", "", f"Written by `{cmd}`. Reported only.", "",
         f"- {first.get('n_query', '–')} query wells, {first.get('n_query_cross_exp', '–')} of them with a correct well in "
         f"another experiment ({first.get('n_pert_cross_exp', '–')} perturbations). Pre-Harmony values in parentheses.", "",
         "## Methods (three seeds, mean ± SD, post-Harmony)", "", f"| Method | {head} |", "|---|---|---|---|"]
    for m, row in res["table"].items():
        if row is None:
            L.append(f"| {m} | incomplete | incomplete | incomplete |")
            continue
        L.append(f"| {m} | " + " | ".join(f"{_ms(row['post_' + k])} ({_ms(row['pre_' + k])})" for k in cols) + " |")
    L += ["", f"## {cfg['pvil']} minus each method, R@10 without the same experiment", ""]
    pm = {k: v for k, v in res["pvil_minus"].items() if not k.startswith("_")}
    if pm:
        L += [f"Hierarchical bootstrap, {cfg['bootstrap']['n_boot']} resamples, {res['pvil_minus'].get('_n_units')} units.", "",
              "| Method | Difference | 95% CI |", "|---|---|---|"]
        L += [f"| {m} | {v['diff']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] |" for m, v in pm.items()]
    else:
        L.append("Incomplete.")
    refs = [r for r in res["runs"] if not r["judged"]]
    if refs:
        L += ["", "## Reference (frozen features, seed 0)", "", f"| Reference | {head} |", "|---|---|---|---|"]
        for r in refs:
            L.append(f"| {r['name']} | " + (" | ".join(f"{r['post_' + k]:.4f} ({r['pre_' + k]:.4f})" for k in cols)
                                            if r["done"] else "incomplete | incomplete | incomplete") + " |")
    nl = res["nulls"]
    L += ["", "## Embeddings without gene information", "", "| Embedding | Metric | Value |", "|---|---|---|",
          f"| experiment one-hot | standard R@10 | {nl['exp_id_R@10'][0]:.4f} ± {nl['exp_id_R@10'][1]:.4f} |",
          f"| experiment-pair one-hot | R@10 without the same experiment | {nl['twin_id_R@10_no_same_exp'][0]:.4f} ± "
          f"{nl['twin_id_R@10_no_same_exp'][1]:.4f} |",
          f"| random, 128 dimensions | standard R@10 | {nl['random_R@10']:.4f} |", ""]
    return "\n".join(L)


def main():
    global PATHS
    PATHS = OmegaConf.load(REPO / "configs/paths.yaml")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=list(SFX), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=None, help="NAME=REL,... instead of the runs of the config")
    config_mode(ap.parse_args())


PATHS = None
if __name__ == "__main__":
    main()
