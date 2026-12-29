"""Verdict and report on the retention ratios (H3).

Run: python scripts/report_retention.py --config configs/judge/H3_retention.yaml --split heldout \\
         --out results/E1retention/heldout_3ds

rho_a = R@10(S) / R@10(C) and rho_w = mAP(S) / mAP(C), post-Harmony, as the mean of the per-seed ratios.
A dataset meets the rule when the lower 95% bound of the PVIL rho_a exceeds criterion 1, the largest
published backbone ratio, and the lower bound of its difference to the control exceeds 0. H3 is supported
when every judged dataset meets it. The intervals use the hierarchical bootstrap of judge_e1.py.

Output: <out>/retention.json, <out>/summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import judge_e1 as J  # noqa: E402
from pvil.eval import run_info  # noqa: E402

RULE = "the retention rule, registered before the S and N input results were read"
TRAIN_VIEW = "C"


def load_view_run(rel: str, ds: str, seed: int, split: str, view: str, root: Path | None = None,
                  train_view: str = TRAIN_VIEW) -> dict | None:
    """The result of one run under one input view, or None when it is absent."""
    d = (root or REPO / "results") / rel
    sfx = J.SFX[split] + ("" if view == train_view else f"_in{view}")
    f = d / f"metrics{sfx}.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    want = {"protocol": "P-strict", "eval_split": split, "seed": seed, "dataset": ds, "view": train_view}
    bad = [k for k, v in want.items() if m.get(k) != v]
    if (m.get("input_view") or train_view) != view:
        bad.append("input_view")
    if m.get("component") not in (None, "cn"):
        bad.append("component")
    if m.get("alpha", 1.0) != 1.0:
        bad.append("alpha")
    if (m.get("postprocess") or {}).get("pca_dim") is not None:
        bad.append("postprocess.pca_dim (PCA is omitted here)")
    if bad:
        raise SystemExit(f"{f}: not usable ({', '.join(bad)} do not match)")
    pp = pd.read_csv(d / f"per_perturbation{sfx}.csv")
    out = {"dir": rel, "file": f.name, "config_path": m.get("config_path")}
    for st in J.STAGES:
        s = pp[pp.stage == st].set_index("label")
        r10, mp = s["R@10"].dropna(), s["mean_average_precision"].dropna()
        agg = m["metrics"][st]
        for name, got, exp in (("R@10", r10.mean(), agg["recall"]["R@10"]), ("mAP", mp.mean(), agg["replicate_map"]["mAP"])):
            if abs(got - exp) > J.TOL:
                raise SystemExit(f"{rel} {view} {st} {name}: recomputing per_perturbation gives {got:.12f} against {exp:.12f} in metrics")
        out[st] = {"r10": r10, "map": mp}
    return out


def load_method_views(paths: list[str], ds: str, seeds: list[int], split: str, views: list[str],
                      root: Path | None = None, train_view: str = TRAIN_VIEW) -> dict[str, list | None]:
    if len(paths) != len(seeds):
        raise SystemExit(f"{ds}: {len(paths)} paths for {len(seeds)} seeds")
    out = {}
    for v in dict.fromkeys([train_view, *views]):
        runs = [load_view_run(p, ds, s, split, v, root, train_view) for p, s in zip(paths, seeds)]
        out[v] = None if any(r is None for r in runs) else runs
    for v in views:
        if v != train_view and out[train_view] is not None and out[v] is not None:
            for a, b in zip(out[train_view], out[v]):
                if a["config_path"] != b["config_path"]:
                    raise SystemExit(f"{a['dir']}: config_path of input {v} is {b['config_path']} "
                                     f"≠ {train_view} {a['config_path']}")
    return out


def criterion1(h3: dict, ds: str) -> dict:
    """The largest published R@10(S)/R@10(C) over the benchmark backbones."""
    tab = h3["criterion1"]["r10"][ds]
    ratios = {b: float(v["S"]) / float(v["C"]) for b, v in tab.items()}
    best = max(ratios, key=ratios.get)
    return {"value": ratios[best], "backbone": best, "ratios": ratios}


def seed_ratios(XV: np.ndarray, XC: np.ndarray) -> np.ndarray:
    return np.nanmean(XV, axis=1) / np.nanmean(XC, axis=1)


def ratio_boot(XV: dict[str, np.ndarray], XC: dict[str, np.ndarray], n_boot: int, entropy: list[int]) -> dict[str, np.ndarray]:
    n_units = {A.shape[1] for A in [*XV.values(), *XC.values()]}
    if len(n_units) != 1:
        raise ValueError(f"the number of units differs between methods or inputs: {n_units}")
    n_unit = n_units.pop()
    u = np.random.default_rng(np.random.SeedSequence(list(entropy))).integers(0, n_unit, size=(n_boot, n_unit))
    out = {}
    for m in XV:
        V, C = XV[m], XC[m]
        if V.shape != C.shape:
            raise ValueError(f"{m}: array shapes differ between input views: {V.shape} and {C.shape}")
        n_seed = V.shape[0]
        s = np.random.default_rng(np.random.SeedSequence(list(entropy) + [J.method_key(m)])).integers(
            0, n_seed, size=(n_boot, n_seed))
        out[m] = np.array([float(np.mean(seed_ratios(V[s[b]][:, u[b]], C[s[b]][:, u[b]]))) for b in range(n_boot)])
    return out


def ci(x: np.ndarray, level: float) -> list[float]:
    lo, hi = np.percentile(x, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return [float(lo), float(hi)]


def judge_dataset(pt: dict[str, float], boot: dict[str, np.ndarray], pv: str, ctrl: str, c1: float, level: float) -> dict:
    """Whether one dataset meets both criteria; None where a result is missing."""
    e = {"pvil": None, "criterion2": None, "vs_criterion1": None, "vs_control": None, "met": None}
    if pv in pt:
        e["pvil"] = {"rho_a": pt[pv], "ci": ci(boot[pv], level)}
        e["vs_criterion1"] = e["pvil"]["ci"][0] > c1
    if ctrl in pt:
        e["criterion2"] = pt[ctrl]
    if pv in pt and ctrl in pt:
        d = ci(boot[pv] - boot[ctrl], level)
        e["vs_control"] = {"diff": pt[pv] - pt[ctrl], "ci": d, "met": d[0] > 0}
        e["met"] = bool(e["vs_criterion1"] and e["vs_control"]["met"])
    return e


def decide_h3(met: dict[str, bool | None]) -> dict:
    v = J.all_or_none(list(met.values()))
    return {"value": v, "label": J.label(v, "supported", "not supported"),
            "datasets": {ds: J.label(x, "met", "not met") for ds, x in met.items()}}


def evidence(h3: dict, jc: dict, split: str, t2flags: pd.Series | None, root: Path | None = None) -> tuple[dict, dict]:
    bs, seeds, pv, ctrl = jc["bootstrap"], list(jc["seeds"]), jc["pvil"], h3["control"]
    views, jv = list(h3["report_views"]), h3["judged_view"]
    ev, rep = {}, {}
    for ds in jc["datasets"]:
        target2 = ds == "jump_cp" and split == "val" and jc["jump_val_metric"] == "target2"

        def judged(s: pd.Series) -> pd.Series:
            if not target2:
                return s
            f = t2flags.reindex(s.index)
            if f.isna().any():
                raise SystemExit(f"{ds}: {int(f.isna().sum())} query perturbations without a TARGET2 flag")
            return s[f.to_numpy(dtype=bool)]

        runs = {m: load_method_views(p, ds, seeds, split, views, root) for m, p in jc["runs"][ds].items()}
        c1 = criterion1(h3, ds)
        e = {"criterion1": c1, **judge_dataset({}, {}, pv, ctrl, c1["value"], bs["ci"])}
        r = {"table": {}, "delta": {}, "n_units": {}, "missing": {},
             "inputs": {m: {v: None if rr is None else [{"dir": x["dir"], "file": x["file"]}
                                                       for x in rr] for v, rr in vv.items()} for m, vv in runs.items()}}
        for v in views:
            have = {m: vv for m, vv in runs.items() if vv[TRAIN_VIEW] is not None and vv[v] is not None}
            r["missing"][v] = [m for m in runs if m not in have]
            r["table"][v], r["delta"][v] = {st: {} for st in J.STAGES}, {}
            if not have:
                continue
            for st in J.STAGES:
                X = {}
                for metric, get in (("r10", lambda x: judged(x[st]["r10"])), ("map", lambda x: x[st]["map"])):
                    series = {f"{m}|{w}": [get(x) for x in vv[w]] for m, vv in have.items() for w in (TRAIN_VIEW, v)}
                    A, units = J.unit_matrix(series, f"{ds} {v} {st} {metric}")
                    X[metric] = {w: {m: A[f"{m}|{w}"] for m in have} for w in (TRAIN_VIEW, v)}
                    if st == "post_harmony":
                        r["n_units"][f"{v}_{metric}"] = len(units)
                pts = {}
                for m in have:
                    ra = seed_ratios(X["r10"][v][m], X["r10"][TRAIN_VIEW][m])
                    rw = seed_ratios(X["map"][v][m], X["map"][TRAIN_VIEW][m])
                    r["table"][v][st][m] = {
                        "r10_C": J.mean_sd(list(np.nanmean(X["r10"][TRAIN_VIEW][m], axis=1))),
                        f"r10_{v}": J.mean_sd(list(np.nanmean(X["r10"][v][m], axis=1))),
                        "map_C": J.mean_sd(list(np.nanmean(X["map"][TRAIN_VIEW][m], axis=1))),
                        f"map_{v}": J.mean_sd(list(np.nanmean(X["map"][v][m], axis=1))),
                        "rho_a": J.mean_sd(list(ra)), "rho_w": J.mean_sd(list(rw))}
                    pts[m] = (float(np.mean(ra)), float(np.mean(rw)))
                if st != "post_harmony":
                    continue
                ent = lambda k: [int(bs["rng_seed"]), J.DATASET_ID[ds], int(h3["metric_id"][k])]  # noqa: E731
                ba = ratio_boot(X["r10"][v], X["r10"][TRAIN_VIEW], bs["n_boot"], ent(f"rho_a_{v}"))
                bw = ratio_boot(X["map"][v], X["map"][TRAIN_VIEW], bs["n_boot"], ent(f"rho_w_{v}"))
                pa, pw = {m: p[0] for m, p in pts.items()}, {m: p[1] for m, p in pts.items()}
                if pv in have:
                    r["delta"][v] = {m: {"rho_a": J.sup_ci(ba, pa, pv, m, bs["ci"]), "rho_w": J.sup_ci(bw, pw, pv, m, bs["ci"])}
                                     for m in have if m != pv}
                if v == jv:
                    e.update(judge_dataset(pa, ba, pv, ctrl, c1["value"], bs["ci"]))
        ev[ds], rep[ds] = e, r
    return ev, rep


def summary_md(h3: dict, jc: dict, split: str, ev: dict, rep: dict, ver: dict, cmd: str) -> str:
    pv, ctrl, jv = jc["pvil"], h3["control"], h3["judged_view"]
    lv = int(round(100 * jc["bootstrap"]["ci"]))
    L = [f"# H3, retention ratios ({split})", "",
         f"Configuration: `configs/judge/H3_retention.yaml`, runs from `{h3['judge_config']}`.",
         f"ρ_a = R@10({jv})/R@10(C), ρ_w = mAP({jv})/mAP(C), post-Harmony, mean of the per-seed ratios. "
         f"CI: hierarchical bootstrap, {jc['bootstrap']['n_boot']} resamples, two-sided {lv}%."
         + (" JUMP-CP validation R@10 uses TARGET2." if split == "val" else ""),
         f"Criterion 1: largest S/C ratio of the three backbones in {h3['criterion1']['source']}. Criterion 2: ρ_a of {ctrl}.",
         f"Command: `{cmd}`", ""]
    if split != "heldout":
        L += ["**Validation values are for reference; the verdict uses the held-out batch.**", ""]
    L += ["## Verdict", "",
          f"| Dataset | Criterion 1 (backbone) | Criterion 2 ({ctrl} ρ_a) | {pv} ρ_a [{lv}% CI] | Above criterion 1 | {pv} − {ctrl} [{lv}% CI] | Result |",
          "|---|---|---|---|---|---|---|"]
    for ds, e in ev.items():
        c1, p, vc = e["criterion1"], e["pvil"], e["vs_control"]
        L.append(f"| {ds} | {c1['value']:.4f} ({c1['backbone']}) | {J._f(e['criterion2'])} | "
                 + ("–" if p is None else f"{p['rho_a']:.4f} [{p['ci'][0]:.4f}, {p['ci'][1]:.4f}]") + " | "
                 + J._ok(e["vs_criterion1"], "yes", "no") + " | "
                 + ("–" if vc is None else f"{vc['diff']:+.4f} [{vc['ci'][0]:+.4f}, {vc['ci'][1]:+.4f}]") + " | "
                 + ver["datasets"][ds] + " |")
    L += ["", f"**H3: {ver['label']}**", ""]
    for st, head in (("post_harmony", "post-Harmony"), ("pre_harmony", "pre-Harmony, reported only")):
        L += [f"## Retention by method ({head}, three seeds, mean ± SD)", ""]
        for ds, r in rep.items():
            L += [f"### {ds}", "",
                  "| Method | R@10 C | " + " | ".join(f"R@10 {v}" for v in h3["report_views"]) + " | mAP C | "
                  + " | ".join(f"mAP {v}" for v in h3["report_views"]) + " | "
                  + " | ".join(f"ρ_a {v} | ρ_w {v}" for v in h3["report_views"]) + " |",
                  "|" + "---|" * (3 + 3 * len(h3["report_views"]))]
            for m in jc["runs"][ds]:
                rows = [r["table"][v][st].get(m) for v in h3["report_views"]]
                base = next((x for x in rows if x is not None), None)
                if base is None:
                    L.append(f"| {m} |" + " – |" * (2 + 3 * len(h3["report_views"])))
                    continue
                cells = [J._ms(base["r10_C"])] + [J._ms(x[f"r10_{v}"]) if x else "–" for x, v in zip(rows, h3["report_views"])]
                cells += [J._ms(base["map_C"])] + [J._ms(x[f"map_{v}"]) if x else "–" for x, v in zip(rows, h3["report_views"])]
                for x in rows:
                    cells += [J._ms(x["rho_a"]), J._ms(x["rho_w"])] if x else ["–", "–"]
                L.append(f"| {m} | " + " | ".join(cells) + " |")
            L.append("")
    L += [f"## {pv} minus each method, Δρ (post-Harmony, {lv}% CI, reported only)", "",
          "| Dataset | Method | " + " | ".join(f"Δρ_a {v} | Δρ_w {v}" for v in h3["report_views"]) + " |",
          "|" + "---|" * (2 + 2 * len(h3["report_views"]))]
    for ds, r in rep.items():
        for m in jc["runs"][ds]:
            if m == pv:
                continue
            cells = []
            for v in h3["report_views"]:
                d = r["delta"].get(v, {}).get(m)
                cells += ["–", "–"] if d is None else [
                    f"{d[k]['diff']:+.4f} [{d[k]['ci'][0]:+.4f}, {d[k]['ci'][1]:+.4f}]" for k in ("rho_a", "rho_w")]
            L.append(f"| {ds} | {m} | " + " | ".join(cells) + " |")
    L += ["", "## Inputs", ""]
    for ds, r in rep.items():
        miss = {v: ms for v, ms in r["missing"].items() if ms}
        L.append(f"- {ds}: {r['n_units'] or '–'} units" + (f", missing {miss}" if miss else ""))
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/judge/H3_retention.yaml")
    ap.add_argument("--split", choices=["val", "heldout"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    h3 = yaml.safe_load((REPO / args.config).read_text())
    jc = J.load_config(h3["judge_config"])
    if list(jc["seeds"]) != [0, 1, 2]:
        raise SystemExit("seeds have to be [0, 1, 2]")
    t2 = J._load_module("diag_jump_target2").target2_flags() if args.split == "val" else None
    ev, rep = evidence(h3, jc, args.split, t2)
    ver = decide_h3({ds: e["met"] for ds, e in ev.items()})
    cmd = f"python scripts/report_retention.py --config {args.config} --split {args.split} --out {args.out}"
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    doc = {"rule": RULE, "split": args.split, "config": args.config, "command": cmd, "settings": h3,
           "verdict": ver, "evidence": ev, "report": rep}
    (out / "retention.json").write_text(json.dumps(J.jsonable(doc), indent=2, ensure_ascii=False) + "\n")
    (out / "summary.md").write_text(summary_md(h3, jc, args.split, ev, rep, ver, cmd))
    run_info.save(out, run_info.collect(args.config, None, protocol="P-strict", split=args.split))
    print(f"H3 {ver['label']} {ver['datasets']}")
    print("saved", out / "summary.md")


if __name__ == "__main__":
    main()
