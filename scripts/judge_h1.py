"""Verdict on the decomposition of the context component.

The input view of a model trained on the N view is changed at test time and the neighbour component is
measured:
  g_a = R@10(N) - R@10(S), cross-batch and post-Harmony
  g_w = mAP(N) - mAP(S), within-study and reported only
A dataset meets the criterion when the lower bound of the 95% interval of g_a exceeds 0, and the
hypothesis is supported once at least `rule.datasets_required` of the three do.
The interval comes from the same hierarchical bootstrap as the main verdict (seed, then query
perturbation). As the views come from one run, the unit and seed draws are shared across views, which
pairs the comparison.

No number is transcribed or recomputed by hand.
Output: <out>/h1.json and <out>/summary.md
Run: python scripts/judge_h1.py --config configs/judge/H1_views.yaml --split val --out results/E1views/val_3ds
For the validation batch only: this experiment does not read the test batch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import judge_e1 as J  # noqa: E402
import report_retention as R  # noqa: E402
from pvil.eval import run_info  # noqa: E402

RULE = "the registered rule for this hypothesis, with its bootstrap and interval"
STAGE = "post_harmony"
METRICS = {"r10": "R@10", "map": "mAP"}


def arrays(by_view: dict[str, list | None], metric: str, stage: str = STAGE) -> dict[str, np.ndarray]:
    """view -> a (seed, unit) array; the order of the units, that is the perturbations, has to be the same
    for every view and seed."""
    labels, out = None, {}
    for v, runs in by_view.items():
        if runs is None:
            continue
        rows = []
        for r in runs:
            s = r[stage][metric]
            if labels is None:
                labels = list(s.index)
            elif set(s.index) != set(labels):
                raise SystemExit(f"{r['dir']} {v}: the perturbation list differs from the other views")
            rows.append(s.reindex(labels).to_numpy(dtype=float))
        out[v] = np.array(rows)
    return out


def paired_boot(X: dict[str, np.ndarray], n_boot: int, entropy: list[int]) -> dict[str, np.ndarray]:
    """Hierarchical bootstrap: each replicate draws the units once and the seeds once, and both draws are
    shared across views. The values come from one run under different input views, so the interval of the
    difference only means something while the pairing is kept."""
    sizes = {A.shape for A in X.values()}
    if len(sizes) != 1:
        raise ValueError(f"the array shapes differ between views: {sizes}")
    n_seed, n_unit = sizes.pop()
    u = np.random.default_rng(np.random.SeedSequence(list(entropy))).integers(0, n_unit, size=(n_boot, n_unit))
    s = np.random.default_rng(np.random.SeedSequence(list(entropy) + [J.method_key("paired_views")])).integers(
        0, n_seed, size=(n_boot, n_seed))
    return {v: np.array([float(np.nanmean(np.nanmean(A[s[b]][:, u[b]], axis=0))) for b in range(n_boot)])
            for v, A in X.items()}


def gap(X: dict[str, np.ndarray], boot: dict[str, np.ndarray], high: str, low: str, level: float) -> dict:
    """g = metric(high) - metric(low), as a point estimate with its two-sided interval."""
    d = boot[high] - boot[low]
    lo, hi = np.percentile(d, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"diff": J.point(X[high]) - J.point(X[low]), "ci": [float(lo), float(hi)], "met": bool(lo > 0)}


def density_recovery(X: dict[str, np.ndarray]) -> float | None:
    """r_dens = (M(SD) - M(S)) / (M(C) - M(S)); None when the denominator is close to zero."""
    if not {"SD", "S", "C"} <= set(X):
        return None
    sd, s, c = (J.point(X[k]) for k in ("SD", "S", "C"))
    return None if abs(c - s) < 1e-12 else float((sd - s) / (c - s))


def decide(per_ds: dict[str, dict], required: int) -> dict:
    """The hypothesis holds once at least `required` datasets meet the criterion."""
    met = {ds: d["judged"]["met"] for ds, d in per_ds.items() if d.get("judged")}
    ok = sum(met.values()) >= required
    return {"value": ok, "label": "supported" if ok else "not supported",
            "n_met": int(sum(met.values())), "required": int(required),
            "datasets": {ds: ("met" if m else "not met") for ds, m in met.items()}}


def evidence(cfg: dict, jc: dict, split: str, root: Path | None = None) -> tuple[dict, dict]:
    bs, seeds = jc["bootstrap"], list(jc["seeds"])
    judged, tv = cfg["judged"], cfg["train_view"]
    ev, rep = {}, {}
    for ds, paths in cfg["runs"].items():
        by_view = R.load_method_views(paths, ds, seeds, split, list(cfg["report_views"]), root, train_view=tv)
        missing = [v for v, r in by_view.items() if r is None]
        if missing:
            ev[ds] = {"missing": missing}
            rep[ds] = {"missing": missing}
            continue
        ds_ev, ds_rep = {}, {"views": {}, "inputs": [r["dir"] for r in by_view[tv]]}
        for met in METRICS:
            X = arrays(by_view, met)
            ent = [int(bs["rng_seed"]), J.DATASET_ID[ds], int(cfg["metric_id"][f"g_{met}"])]
            boot = paired_boot(X, int(bs["n_boot"]), ent)
            ds_ev[met] = gap(X, boot, judged["high"], judged["low"], float(bs["ci"]))
            for v, A in X.items():
                ds_rep["views"].setdefault(v, {})[met] = {
                    "mean": J.point(A), "sd": float(np.std(np.nanmean(A, axis=1), ddof=1)),
                    "seeds": [float(x) for x in np.nanmean(A, axis=1)]}
            ds_rep.setdefault("r_dens", {})[met] = density_recovery(X)
        ds_ev["judged"] = ds_ev[judged["metric"]]
        ev[ds], rep[ds] = ds_ev, ds_rep
    return ev, rep


def summary_md(cfg: dict, jc: dict, split: str, ev: dict, rep: dict, ver: dict, cmd: str) -> str:
    judged, bs = cfg["judged"], jc["bootstrap"]
    lv = int(round(100 * float(bs["ci"])))
    L = [f"# Verdict on the context component ({split})", "",
         f"Rule: {RULE}. Configuration: `{cfg['_path']}`.",
         f"g_a = R@10({judged['high']}) - R@10({judged['low']}), post-Harmony. "
         f"The interval comes from a hierarchical bootstrap of {bs['n_boot']} resamples (seed, then query "
         f"perturbation), two-sided at {lv}%. The unit and seed draws are shared across input views, which "
         f"pairs the comparison within one run.",
         f"Model: trained on the {cfg['train_view']} view, three seeds. Command: `{cmd}`", "",
         "## Verdict", "",
         f"**{ver['label']}** ({ver['n_met']} of {len(cfg['runs'])} datasets met the criterion; support "
         f"requires at least {ver['required']})", "",
         "| dataset | g_a = R@10(N) - R@10(S) | 95% CI | met | g_w = mAP(N) - mAP(S) | 95% CI |",
         "|---|---|---|---|---|---|"]
    for ds in cfg["runs"]:
        e = ev.get(ds, {})
        if "missing" in e:
            L.append(f"| {ds} | incomplete ({', '.join(e['missing'])} absent) | - | - | - | - |")
            continue
        a, w = e["r10"], e["map"]
        L.append(f"| {ds} | {a['diff']:+.4f} | [{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] | {'met' if a['met'] else 'not met'} "
                 f"| {w['diff']:+.4f} | [{w['ci'][0]:+.4f}, {w['ci'][1]:+.4f}] |")
    L += ["", "The judged quantity is g_a; g_w is reported only. A positive g_a whose interval excludes 0 "
          "means the component transfers, while a positive g_w with an interval of g_a that contains 0 means "
          "a within-study shortcut.", "",
          "## Values per input view (three-seed mean and SD, post-Harmony)", ""]
    for ds in cfg["runs"]:
        r = rep.get(ds, {})
        if "missing" in r:
            continue
        L += [f"### {ds}", "", "| input view | R@10 | mAP |", "|---|---|---|"]
        for v in cfg["report_views"]:
            t = r["views"].get(v)
            if t:
                L.append(f"| {v} | {t['r10']['mean']:.4f} ± {t['r10']['sd']:.4f} | {t['map']['mean']:.4f} ± {t['map']['sd']:.4f} |")
        rd = r.get("r_dens") or {}
        pretty = ", ".join(f"{METRICS[m]} {rd[m]:.3f}" for m in METRICS if rd.get(m) is not None)
        L += ["", f"Density recovery r_dens = (M(SD) - M(S)) / (M(C) - M(S)): {pretty or '-'}", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/judge/H1_views.yaml")
    ap.add_argument("--split", choices=["val"], default="val", help="this experiment uses the validation batch only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = J.load_config(a.config)
    cfg["_path"] = a.config
    jc = J.load_config(cfg["judge_config"])
    ev, rep = evidence(cfg, jc, a.split)
    ver = decide(ev, int(cfg["rule"]["datasets_required"]))
    cmd = f"python scripts/judge_h1.py --config {a.config} --split {a.split} --out {a.out}"
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    doc = {"rule": RULE, "split": a.split, "config": a.config, "command": cmd,
           "settings": {k: v for k, v in cfg.items() if k != "runs"},
           "bootstrap": jc["bootstrap"], "seeds": jc["seeds"],
           "verdict": ver, "evidence": ev, "report": rep}
    (out / "h1.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(summary_md(cfg, jc, a.split, ev, rep, ver, cmd), encoding="utf-8")
    run_info.save(out, run_info.collect(a.config, None, protocol="P-strict", split=a.split))
    print(f"H1 {ver['label']}", {k: v for k, v in ver["datasets"].items()})
    print("saved", out / "summary.md")


if __name__ == "__main__":
    main()
