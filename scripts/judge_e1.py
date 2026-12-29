"""The three-seed verdict, shared by the validation and the test evaluation. It computes exactly the
rules that were registered before the results were read.

Run: source scripts/env.sh && python scripts/judge_e1.py --config configs/judge/E1_3seed.yaml --split val \
        --out results/E1judge/val
  For the final verdict over the three datasets:
  --config configs/judge/E1_3seed_3ds.yaml --out results/E1judge/heldout_3ds

Input: the runs of the config, that is the seed 0, 1 and 2 directories under results/. Validation reads
the *_val files and the held-out evaluation the files without a suffix:
  metrics{sfx}.json, per_perturbation{sfx}.csv (R@10 and mAP), metrics_cp_scib{sfx}.json (CP r and scIB)
  and cp_per_feature{sfx}.csv. Only result files are read; nothing is embedded or evaluated here.

The rules, in summary:
  Every metric is post-Harmony. R@10 follows the fixed definition on RxRx1 and RxRx3-core; on the JUMP-CP
  validation batch it is the TARGET2 set (diag_jump_target2.target2_flags) and on the held-out batch the
  fixed definition.
  Hierarchical bootstrap of n_boot resamples: each replicate draws the units (perturbations) once, with
  replacement, and uses that draw for every method and seed, so the comparison is paired, while the seeds
  are drawn separately per method. The statistic is the mean over units of the seed means. The rng is
  SeedSequence([rng_seed, dataset, metric(, method)]).
  Main hypothesis (required): on every judged dataset of the config, the lower bound of the two-sided 95%
  interval of PVIL minus the control, and of PVIL minus the strongest baseline (the largest three-seed
  mean judged R@10 within strongest_pool), exceeds 0.
  Secondary claim: second_claim.superiority asks for the same superiority as the main hypothesis, and
  second_claim.noninferiority asks the one-sided 95% upper bound of (control - PVIL) and
  (strongest - PVIL) to stay below delta for R@10.
  Target: (a) on every dataset, the lower bound of PVIL minus the strongest published backbone
  (sota_pool) exceeds 0; (b) non-inferiority to the control in mAP (hierarchical, upper bound below
  delta_mAP), in CP r (on the cp_r_judged datasets only, bootstrapped over features as the median of the
  per-feature seed means, upper bound below delta_CP) and in scIB Bio (the difference of the seed means
  below delta_Bio). The target is met when (a) holds on every judged dataset and (b) holds throughout.
  Reported only: the means and standard deviations, the pre-Harmony values, the whole-query and
  non-TARGET2 R@10 on the JUMP validation batch, Wilcoxon over the per-perturbation differences of the
  seed-mean R@10 with the zeros dropped, plus Holm where the whole family is present, the sensitivity of
  CP r (a seed-then-feature hierarchy) and the reference runs on fixed features.
  Where a result is missing, that item and every verdict that uses it reads as incomplete; nothing is
  substituted and no verdict is reached from a part of the inputs.

Output: <out>/verdict.json, which carries no timestamp and is byte-identical for identical inputs,
<out>/summary.md and <out>/run_info.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval import run_info  # noqa: E402

SFX = {"val": "_val", "heldout": ""}
STAGES = ("post_harmony", "pre_harmony")
TOL = 1e-9
CFG_IGNORE = ("seed", "experiment", "method", "hp", "paths", "eval", "postprocess")
DATASET_ID = {"rxrx1": 0, "jump_cp": 1, "rxrx3_core": 2}
METRIC_ID = {"r10": 0, "map": 1, "cp": 2, "cp_seed": 3}
RULE = "the three-seed judging rules, registered before the results were read"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train_config(run_dir: Path) -> dict:
    c = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=False)
    return {k: v for k, v in c.items() if k not in CFG_IGNORE}


def load_run(rel: str, ds: str, seed: int, split: str, root: Path | None = None) -> dict | None:
    """The judging input of one run, or None when the metrics file is absent. Mismatched metadata, or an
    aggregate that does not survive recomputation, stops the run."""
    d = (root or REPO / "results") / rel
    sfx = SFX[split]
    f = d / f"metrics{sfx}.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    want = {"protocol": "P-strict", "eval_split": split, "seed": seed, "dataset": ds}
    bad = [k for k, v in want.items() if m.get(k) != v]
    if m.get("component") not in (None, "cn") or m.get("input_view") not in (None, "C"):
        bad.append("component/input_view")
    if m.get("alpha", 1.0) != 1.0:
        bad.append("alpha")
    if (m.get("postprocess") or {}).get("pca_dim") is not None:
        bad.append("postprocess.pca_dim (PCA is omitted here)")
    if bad:
        raise SystemExit(f"{f}: not usable for the verdict ({', '.join(bad)} do not match)")
    pp = pd.read_csv(d / f"per_perturbation{sfx}.csv")
    out = {"dir": rel, "config_path": m.get("config_path"), "cfg": train_config(d),
           "cp": None, "bio": None}
    for st in STAGES:
        s = pp[pp.stage == st].set_index("label")
        r10, mp = s["R@10"].dropna(), s["mean_average_precision"].dropna()
        agg = m["metrics"][st]
        for name, got, exp in (("R@10", r10.mean(), agg["recall"]["R@10"]), ("mAP", mp.mean(), agg["replicate_map"]["mAP"])):
            if abs(got - exp) > TOL:
                raise SystemExit(f"{rel} {st} {name}: recomputing per_perturbation gives {got:.12f} against {exp:.12f} in metrics")
        out[st] = {"r10": r10, "map": mp}
    cpj, cpc = d / f"metrics_cp_scib{sfx}.json", d / f"cp_per_feature{sfx}.csv"
    if cpj.exists():
        c = json.loads(cpj.read_text())
        if c.get("seed") != seed or c.get("eval_split") != split or c.get("dataset") != ds:
            raise SystemExit(f"{cpj}: seed, split or dataset do not match")
        if "cp_prediction" in c and cpc.exists():
            cp = pd.read_csv(cpc)
            out["cp"] = {}
            for st in STAGES:
                s = cp[cp.stage == st].set_index("feature")["pearson_r"]
                exp = c["cp_prediction"][st]["median_r"]
                if abs(float(np.nanmedian(s.to_numpy())) - exp) > TOL:
                    raise SystemExit(f"{rel} {st} CP r: recomputing cp_per_feature differs from metrics_cp_scib {exp:.12f}")
                out["cp"][st] = s
        if c.get("scib"):
            out["bio"] = {st: float(c["scib"][st]["bio"]) for st in STAGES}
    return out


def load_method(paths: list[str] | None, ds: str, seeds: list[int], split: str, root: Path | None = None):
    """Seeds 0, 1 and 2 of one method, or None when any is absent. A training config that differs between
    seeds outside CFG_IGNORE stops the run."""
    if paths is None:
        return None
    if len(paths) != len(seeds):
        raise SystemExit(f"{ds}: {len(paths)} paths against {len(seeds)} seeds")
    runs = [load_run(p, ds, s, split, root) for p, s in zip(paths, seeds)]
    if any(r is None for r in runs):
        return None
    base = runs[0]["cfg"]
    for r in runs[1:]:
        if r["cfg"] != base:
            keys = sorted(k for k in set(base) | set(r["cfg"]) if base.get(k) != r["cfg"].get(k))
            raise SystemExit(f"{ds}: the training config differs between seeds ({runs[0]['dir']} against {r['dir']}: {keys})")
    return runs


def unit_matrix(series: dict[str, list[pd.Series]], what: str) -> tuple[dict[str, np.ndarray], list]:
    """A (seed, unit) array per method; every method and seed has to share one unit set, so that the
    comparison is paired."""
    ref = None
    for m, ss in series.items():
        for s in ss:
            idx = set(s.index)
            if ref is None:
                ref = idx
            elif idx != ref:
                raise SystemExit(f"{what}: the unit sets differ ({m}: {len(idx)}, reference {len(ref)}, shared {len(idx & ref)})")
    order = sorted(ref)
    return {m: np.vstack([s.reindex(order).to_numpy(dtype=float) for s in ss]) for m, ss in series.items()}, order


def method_key(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def _stat(stat: str):
    return {"mean": np.nanmean, "median": np.nanmedian}[stat]


def hier_boot(X: dict[str, np.ndarray], n_boot: int, entropy: list[int], stat: str = "mean",
              resample_seeds: bool = True) -> dict[str, np.ndarray]:
    """Hierarchical bootstrap, where X[m] is a (seed, unit) array.

    Each replicate draws the unit indices once and uses them for every method and seed, which pairs the
    comparison, while the seed indices are drawn separately per method. The unit rng is
    SeedSequence(entropy) and the seed rng of method m is SeedSequence(entropy + [method_key(m)]), so
    adding or removing another method leaves the replicates of each method unchanged.
    stat is the statistic over units, 'mean' for R@10 and mAP and 'median' for CP r, taken after
    averaging the drawn seeds."""
    n_units = {A.shape[1] for A in X.values()}
    if len(n_units) != 1:
        raise ValueError(f"the number of units differs between methods: {n_units}")
    n_unit = n_units.pop()
    u = np.random.default_rng(np.random.SeedSequence(list(entropy))).integers(0, n_unit, size=(n_boot, n_unit))
    f = _stat(stat)
    out = {}
    for m, A in X.items():
        n_seed = A.shape[0]
        if resample_seeds:
            s = np.random.default_rng(np.random.SeedSequence(list(entropy) + [method_key(m)])).integers(
                0, n_seed, size=(n_boot, n_seed))
        else:
            s = np.broadcast_to(np.arange(n_seed), (n_boot, n_seed))
        out[m] = np.array([f(np.nanmean(A[s[b]][:, u[b]], axis=0)) for b in range(n_boot)])
    return out


def point(A: np.ndarray, stat: str = "mean") -> float:
    """Average the seeds, then take the statistic over units; with 'mean' this equals the mean of the
    three per-seed aggregates."""
    return float(_stat(stat)(np.nanmean(A, axis=0)))


def sup_ci(boot: dict, pt: dict, a: str, b: str, ci: float) -> dict:
    """The point estimate of a - b and its two-sided percentile interval."""
    lo, hi = np.percentile(boot[a] - boot[b], [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    return {"diff": pt[a] - pt[b], "ci": [float(lo), float(hi)]}


def ni_upper(boot: dict, pt: dict, base: str, new: str, q: float) -> dict:
    """The point estimate of (base - new) and its one-sided upper bound at q."""
    return {"diff": pt[base] - pt[new], "upper": float(np.percentile(boot[base] - boot[new], 100 * q))}


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> dict:
    """A Wilcoxon signed-rank test on the per-unit differences a - b of the seed means, with the units
    whose difference is zero dropped."""
    d = np.nanmean(a, axis=0) - np.nanmean(b, axis=0)
    nz = d[d != 0]
    return {"n": int(len(d)), "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum()), "n_tie": int((d == 0).sum()),
            "p": float(wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")}


def mean_sd(v: list[float | None]) -> dict | None:
    if any(x is None for x in v):
        return None
    a = np.asarray(v, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "seeds": [float(x) for x in a]}


def pick_strongest(points: dict[str, float | None], pool: list[str]) -> str | None:
    """The method of the pool with the largest point estimate, ties broken by the pool order; None when
    any method of the pool has no result."""
    if any(points.get(m) is None for m in pool):
        return None
    top = max(points[m] for m in pool)
    return next(m for m in pool if points[m] == top)


def all_or_none(conds: list[bool | None]) -> bool | None:
    """None when any item is incomplete, otherwise whether they all hold."""
    if any(c is None for c in conds):
        return None
    return all(conds)


def label(v: bool | None, yes: str, no: str) -> str:
    return "incomplete" if v is None else (yes if v else no)


def decide(ev: dict, cfg: dict) -> dict:
    """ev[ds] = {"points": {method: judged R@10 point estimate or None}, "sup": {comparator: {"diff","ci"}},
    "ni_r10"/"ni_map"/"ni_cp": {comparator: {"diff","upper"}}, "bio": {"diff": float or None}}. A comparator
    without a result is absent or None."""
    dl, ctrl = cfg["delta"], cfg["control"]
    res, h2_all, sc_all, goal_a, goal_b = {}, [], [], [], []
    for ds in cfg["datasets"]:
        e = ev[ds]
        strong = pick_strongest(e["points"], cfg["strongest_pool"])
        sota = pick_strongest(e["points"], cfg["sota_pool"])

        def sup(m):
            s = e["sup"].get(m) if m else None
            return None if s is None else bool(s["ci"][0] > 0)

        def ni(key, m, delta):
            s = e[key].get(m) if m else None
            return None if s is None or delta is None else bool(s["upper"] < delta)

        h2 = all_or_none([sup(ctrl), sup(strong)])
        r = {"strongest": strong, "sota_strongest": sota,
             "h2": {"vs_control": sup(ctrl), "vs_strongest": sup(strong), "ok": h2}}
        h2_all.append(h2)
        if ds in cfg["second_claim"]["superiority"]:
            sc = h2
            r["second_claim"] = {"kind": "superiority", "vs_control": sup(ctrl), "vs_strongest": sup(strong), "ok": sc}
        elif ds in cfg["second_claim"]["noninferiority"]:
            sc = all_or_none([ni("ni_r10", ctrl, dl["r10"]), ni("ni_r10", strong, dl["r10"])])
            r["second_claim"] = {"kind": "non-inferiority", "vs_control": ni("ni_r10", ctrl, dl["r10"]),
                                 "vs_strongest": ni("ni_r10", strong, dl["r10"]), "ok": sc}
        else:
            raise SystemExit(f"{ds}: the dataset is absent from second_claim")
        sc_all.append(sc)
        ga = sup(sota)
        nis = {"map": ni("ni_map", ctrl, dl["map"])}
        if cfg["cp_r_judged"][ds]:
            nis["cp_r"] = ni("ni_cp", ctrl, dl["cp_r"])
        bio = e["bio"].get("diff")
        nis["scib_bio"] = None if bio is None or dl["scib_bio"] is None else bool(bio < dl["scib_bio"])
        r["goal"] = {"sota": ga, "noninferiority": nis}
        goal_a.append(ga)
        goal_b.extend(nis.values())
        res[ds] = r
    h2 = all_or_none(h2_all)
    sc = all_or_none(sc_all)
    goal = all_or_none(goal_a + goal_b)
    return {"datasets": res,
            "H2": {"ok": h2, "label": label(h2, "supported", "not supported")},
            "second_claim": {"ok": sc, "label": label(sc, "supported", "not supported")},
            "goal": {"ok": goal, "label": label(goal, "met", "not met"),
                     "sota_ok": all_or_none(goal_a), "noninferiority_ok": all_or_none(goal_b)}}


def evidence(cfg: dict, split: str, t2flags: pd.Series | None, root: Path | None = None) -> tuple[dict, dict]:
    """Return (ev, the input of decide, and rep, the reported numbers and the list of inputs)."""
    bs, seeds, pv = cfg["bootstrap"], list(cfg["seeds"]), cfg["pvil"]
    ev, rep = {}, {}
    for ds in cfg["datasets"]:
        runs = {m: load_method(p, ds, seeds, split, root) for m, p in cfg["runs"][ds].items()}
        have = {m: r for m, r in runs.items() if r is not None}
        target2 = ds == "jump_cp" and split == "val" and cfg["jump_val_metric"] == "target2"

        def judged(s: pd.Series) -> pd.Series:
            if not target2:
                return s
            f = t2flags.reindex(s.index)
            if f.isna().any():
                raise SystemExit(f"{ds}: {int(f.isna().sum())} query perturbations carry no TARGET2 flag")
            return s[f.to_numpy(dtype=bool)]

        ent = lambda metric: [int(bs["rng_seed"]), DATASET_ID[ds], METRIC_ID[metric]]  # noqa: E731
        e = {"points": {m: None for m in runs}, "sup": {}, "ni_r10": {}, "ni_map": {}, "ni_cp": {}, "bio": {"diff": None}}
        r = {"table": {}, "inputs": {}, "wilcoxon": {}, "cp_sensitivity": {}, "reference": {}, "n_units": {}}
        for m, rr in runs.items():
            r["inputs"][m] = None if rr is None else [
                {"dir": x["dir"], "config_path": x["config_path"]} for x in rr]
        if have:
            Xr, units = unit_matrix({m: [judged(x["post_harmony"]["r10"]) for x in rr] for m, rr in have.items()},
                                    f"{ds} R@10")
            Xm, _ = unit_matrix({m: [x["post_harmony"]["map"] for x in rr] for m, rr in have.items()}, f"{ds} mAP")
            r["n_units"] = {"r10": len(units), "map": next(iter(Xm.values())).shape[1]}
            pr = {m: point(A) for m, A in Xr.items()}
            pm = {m: point(A) for m, A in Xm.items()}
            e["points"].update(pr)
            for m, rr in have.items():
                row = {"r10": mean_sd([float(judged(x["post_harmony"]["r10"]).mean()) for x in rr]),
                       "map": mean_sd([float(x["post_harmony"]["map"].mean()) for x in rr]),
                       "r10_pre": mean_sd([float(judged(x["pre_harmony"]["r10"]).mean()) for x in rr]),
                       "map_pre": mean_sd([float(x["pre_harmony"]["map"].mean()) for x in rr]),
                       "cp": mean_sd([None if x["cp"] is None else float(np.nanmedian(x["cp"]["post_harmony"]))
                                      for x in rr]),
                       "bio": mean_sd([None if x["bio"] is None else x["bio"]["post_harmony"] for x in rr])}
                if target2:
                    allq = [x["post_harmony"]["r10"] for x in rr]
                    row["r10_all"] = mean_sd([float(s.mean()) for s in allq])
                    row["r10_non_target2"] = mean_sd([float(s[~t2flags.reindex(s.index).to_numpy(dtype=bool)].mean())
                                                      for s in allq])
                r["table"][m] = row
                if abs(row["r10"]["mean"] - pr[m]) > TOL or abs(row["map"]["mean"] - pm[m]) > TOL:
                    raise SystemExit(f"{ds} {m}: the point estimate differs from the mean of the per-seed aggregates")
            if pv in have:
                br = hier_boot(Xr, bs["n_boot"], ent("r10"))
                bm = hier_boot(Xm, bs["n_boot"], ent("map"))
                for m in have:
                    if m == pv:
                        continue
                    e["sup"][m] = sup_ci(br, pr, pv, m, bs["ci"])
                    e["ni_r10"][m] = ni_upper(br, pr, m, pv, bs["one_sided"])
                    e["ni_map"][m] = ni_upper(bm, pm, m, pv, bs["one_sided"])
                    r["wilcoxon"][m] = wilcoxon_p(Xr[pv], Xr[m])
                fam = cfg["holm_family"]
                ps = [r["wilcoxon"].get(m, {}).get("p") for m in fam]
                if all(p is not None and np.isfinite(p) for p in ps):
                    for m, q in zip(fam, multipletests(ps, method="holm")[1]):
                        r["wilcoxon"][m]["p_holm"] = float(q)
                withcp = {m: rr for m, rr in have.items() if all(x["cp"] is not None for x in rr)}
                if pv in withcp and len(withcp) > 1:
                    Xc, feats = unit_matrix({m: [x["cp"]["post_harmony"] for x in rr] for m, rr in withcp.items()},
                                            f"{ds} CP features")
                    pc = {m: point(A, "median") for m, A in Xc.items()}
                    bc = hier_boot(Xc, bs["n_boot"], ent("cp"), "median", resample_seeds=False)
                    bcs = hier_boot(Xc, bs["n_boot"], ent("cp_seed"), "median", resample_seeds=True)
                    r["n_units"]["cp"] = len(feats)
                    for m in withcp:
                        if m != pv:
                            e["ni_cp"][m] = ni_upper(bc, pc, m, pv, bs["one_sided"])
                            r["cp_sensitivity"][m] = ni_upper(bcs, pc, m, pv, bs["one_sided"])
                ctrl = cfg["control"]
                if pv in have and ctrl in have:
                    bp = [x["bio"] for x in have[pv]]
                    bc_ = [x["bio"] for x in have[ctrl]]
                    if all(b is not None for b in bp + bc_):
                        e["bio"]["diff"] = float(np.mean([b["post_harmony"] for b in bc_])
                                                 - np.mean([b["post_harmony"] for b in bp]))
        for name, rel in (cfg.get("reference") or {}).get(ds, {}).items():
            x = load_run(rel, ds, 0, split, root)
            if x is not None:
                s = judged(x["post_harmony"]["r10"])
                r["reference"][name] = {"dir": rel, "r10": float(s.mean()), "map": float(x["post_harmony"]["map"].mean()),
                                        "cp": None if x["cp"] is None else float(np.nanmedian(x["cp"]["post_harmony"]))}
        ev[ds], rep[ds] = e, r
    return ev, rep


def _f(x, nd=4, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _d(x) -> str:
    """Format delta to three decimals, or say that it is not fixed."""
    return "not fixed" if x is None else f"{x:.3f}"


def _ms(v: dict | None) -> str:
    return "–" if v is None else f"{v['mean']:.4f} ± {v['sd']:.4f}"


def _ok(v: bool | None, yes="met", no="not met") -> str:
    return label(v, yes, no)


def summary_md(cfg: dict, split: str, ev: dict, rep: dict, ver: dict, cmd: str) -> str:
    dl, pv, ctrl = cfg["delta"], cfg["pvil"], cfg["control"]
    bs = cfg["bootstrap"]
    L = [f"# Three-seed verdict ({split}, P-strict)", "",
         f"Written by `{cmd}`, following {RULE}. Every number in the tables was computed by that script.", "",
         f"Hierarchical bootstrap of {bs['n_boot']} resamples, with the units drawn once for every method "
         f"and seed and the seeds drawn per method, at rng_seed {bs['rng_seed']}. Superiority means the "
         f"lower bound of the two-sided {bs['ci']:.0%} interval exceeds 0; non-inferiority means the "
         f"one-sided {bs['one_sided']:.0%} upper bound of (comparator - {pv}) stays below delta. "
         f"δ: R@10 {_d(dl['r10'])}, mAP {_d(dl['map'])}, CP r {_d(dl['cp_r'])}, scIB Bio {_d(dl['scib_bio'])}.",
         "", "## Verdict", "",
         "| item | outcome | per dataset |", "|---|---|---|"]
    per = ver["datasets"]

    def ds_line(key):
        out = []
        for ds, r in per.items():
            x = r[key]
            out.append(f"{ds}: {_ok(x['ok'], 'met', 'not met')}")
        return ", ".join(out)
    L.append(f"| main hypothesis (required) | **{ver['H2']['label']}** | {ds_line('h2')} |")
    L.append(f"| secondary claim | **{ver['second_claim']['label']}** | "
             + ", ".join(f"{ds}({r['second_claim']['kind']}): {_ok(r['second_claim']['ok'])}" for ds, r in per.items())
             + " |")
    L.append(f"| target | **{ver['goal']['label']}** | published backbones {_ok(ver['goal']['sota_ok'])}, "
             f"non-inferiority {_ok(ver['goal']['noninferiority_ok'])} |")
    L += ["", "'incomplete' means a result the verdict needs is not in yet; no partial verdict is reached "
          "before every result is present.", ""]

    for ds in cfg["datasets"]:
        e, r, v = ev[ds], rep[ds], per[ds]
        jm = "the TARGET2 set" if (ds == "jump_cp" and split == "val") else "the fixed definition"
        L += [f"## {ds}", "",
              f"The judged R@10 follows {jm} over {r['n_units'].get('r10', '-')} query perturbations. "
              f"The strongest baseline is {v['strongest'] or 'incomplete'} and the strongest published "
              f"backbone {v['sota_strongest'] or 'incomplete'}.", "",
              "### Three-seed mean and SD (post-Harmony)", ""]
        extra = ds == "jump_cp" and split == "val"
        hdr = "| method | R@10 (judged) |" + (" R@10 all queries | R@10 non-TARGET2 |" if extra else "") + \
              " mAP | CP r | scIB Bio | R@10 pre-Harmony | mAP pre-Harmony |"
        L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
        for m in cfg["runs"][ds]:
            t = r["table"].get(m)
            if t is None:
                L.append(f"| {m} | no result |" + " |" * (hdr.count("|") - 3))
                continue
            L.append(f"| {m} | {_ms(t['r10'])} |" + (f" {_ms(t['r10_all'])} | {_ms(t['r10_non_target2'])} |" if extra else "")
                     + f" {_ms(t['map'])} | {_ms(t['cp'])} | {_ms(t['bio'])} | {_ms(t['r10_pre'])} | {_ms(t['map_pre'])} |")
        if not cfg["cp_r_judged"][ds]:
            L += ["", f"On {ds} the CP r is not judged; only its mean and standard deviation are reported."]
        L += ["", f"### {pv} minus the comparator (judged R@10)", "",
              "| comparator | role | diff | 95% CI | superior | one-sided 95% upper bound of (comparator - PVIL) "
              "| non-inferior (delta " + _d(dl["r10"]) + ") | Wilcoxon p (Holm) | up/down/tied |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m in cfg["runs"][ds]:
            if m == pv:
                continue
            roles = []
            if m == ctrl:
                roles.append("control")
            if m == v["strongest"]:
                roles.append("strongest baseline")
            if m == v["sota_strongest"]:
                roles.append("strongest published backbone")
            s, n, w = e["sup"].get(m), e["ni_r10"].get(m), r["wilcoxon"].get(m)
            if s is None:
                L.append(f"| {m} | {', '.join(roles)} | no result | | | | | | |")
                continue
            L.append(f"| {m} | {', '.join(roles)} | {_f(s['diff'], sign=True)} | [{_f(s['ci'][0], sign=True)}, "
                     f"{_f(s['ci'][1], sign=True)}] | {'yes' if s['ci'][0] > 0 else 'no'} | {_f(n['upper'], sign=True)} | "
                     f"{'yes' if n['upper'] < dl['r10'] else 'no'} | {w['p']:.2g} ({_f(w.get('p_holm'), 2) if 'p_holm' in w else '-'}) | "
                     f"{w['n_up']}/{w['n_down']}/{w['n_tie']} |")
        L += ["", "The Wilcoxon tests are reported, not judged; the family is "
              + ", ".join(cfg["holm_family"]) + ", and a Holm value is given once the whole family is present.", "",
              f"### Non-inferiority to {ctrl}", "",
              "| metric | diff (comparator - PVIL) | one-sided 95% upper bound | delta | outcome | method |",
              "|---|---|---|---|---|---|"]
        nis = v["goal"]["noninferiority"]
        for key, name, how, delta in (("ni_map", "mAP", "hierarchical bootstrap (seed, then perturbation)", dl["map"]),
                                      ("ni_cp", "CP r", "bootstrap over features: the median of the per-feature seed means", dl["cp_r"])):
            x = e[key].get(ctrl)
            judged = "map" if key == "ni_map" else "cp_r"
            if judged not in nis:
                verdict = "not judged"
            else:
                verdict = _ok(nis[judged])
            L.append(f"| {name} | {_f(None if x is None else x['diff'], sign=True)} | "
                     f"{_f(None if x is None else x['upper'], sign=True)} | {_d(delta)} | {verdict} | {how} |")
        L.append(f"| scIB Bio | {_f(e['bio']['diff'], sign=True)} | – | {_d(dl['scib_bio'])} | "
                 f"{_ok(nis['scib_bio'])} | difference of the seed means |")
        if r["cp_sensitivity"].get(ctrl):
            c = r["cp_sensitivity"][ctrl]
            L += ["", f"Reported, not judged: the CP r sensitivity under a seed-then-feature bootstrap gives "
                      f"{_f(c['diff'], sign=True)} with a one-sided 95% upper bound of {_f(c['upper'], sign=True)}."]
        if r["reference"]:
            L += ["", "### Reference runs (fixed features, no training, not part of the verdict)", "",
                  "| feature | R@10 (judged) | mAP | CP r |", "|---|---|---|---|"]
            for n, x in r["reference"].items():
                L.append(f"| {n} | {_f(x['r10'])} | {_f(x['map'])} | {_f(x['cp'])} |")
        L.append("")
    L += ["## Inputs", ""]
    for ds in cfg["datasets"]:
        for m, xs in rep[ds]["inputs"].items():
            if xs is None:
                L.append(f"- {ds} {m}: absent")
            else:
                L.append(f"- {ds} {m}: " + ", ".join(f"`{x['dir']}`" for x in xs))
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def load_config(path: str) -> dict:
    return OmegaConf.to_container(OmegaConf.load(REPO / path), resolve=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/judge/E1_3seed.yaml")
    ap.add_argument("--split", choices=["val", "heldout"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if list(cfg["seeds"]) != [0, 1, 2]:
        raise SystemExit("the seeds are fixed at [0, 1, 2]")
    t2 = _load_module("diag_jump_target2").target2_flags() if args.split == "val" else None
    ev, rep = evidence(cfg, args.split, t2)
    ver = decide(ev, cfg)
    cmd = f"python scripts/judge_e1.py --config {args.config} --split {args.split} --out {args.out}"
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    doc = {"rule": RULE, "split": args.split, "config": args.config, "command": cmd,
           "settings": {k: cfg[k] for k in cfg if k not in ("runs", "reference")},
           "verdict": ver, "evidence": ev,
           "report": {ds: {k: v for k, v in r.items()} for ds, r in rep.items()}}
    (out / "verdict.json").write_text(json.dumps(jsonable(doc), indent=2, ensure_ascii=False) + "\n")
    (out / "summary.md").write_text(summary_md(cfg, args.split, ev, rep, ver, cmd))
    run_info.save(out, run_info.collect(args.config, None, protocol="P-strict", split=args.split))
    print(f"main hypothesis {ver['H2']['label']} | secondary claim {ver['second_claim']['label']} | target {ver['goal']['label']}")
    print("saved", out / "summary.md")


if __name__ == "__main__":
    main()
