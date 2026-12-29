"""Leave-one-batch-out evaluation on RxRx1. Reported only; it changes no verdict.

Run: python scripts/report_lobo.py [--out results/E7lobo/report] [--allow-partial]

Folds HEPG2-02, -03 and -04; PVIL, the control and Deep CORAL; three seeds each. The intervals come from
the hierarchical bootstrap of judge_e1.py inside each fold; no interval is pooled over the folds.

Output: <out>/lobo.json, <out>/summary.md, <out>/per_run.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import judge_e1 as J  # noqa: E402
from pvil.eval import run_info  # noqa: E402

RULE = "the RxRx1 leave-one-batch-out rule, registered before the results were read"
DATASET = "rxrx1"
FOLDS = ("02", "03", "04")
SEEDS = (0, 1, 2)
METHODS = ("pvil11", "a1_c", "c2")
TEX = {"pvil11": "PVIL", "a1_c": "control (A1-C)", "c2": "Deep CORAL(C2)"}
PAIRS = (("pvil11", "a1_c"), ("pvil11", "c2"))
VAL_BATCH = "HEPG2-01"
EXCLUDE = ["HEPG2-07"]
STAGES = ("post_harmony", "pre_harmony")


def fold_batch(fold: str) -> str:
    return f"HEPG2-{fold}"


def run_rel(method: str, fold: str, seed: int) -> str:
    return f"E7lobo/{method}_f{fold}/{DATASET}/seed{seed}"


def load_fold(fold: str, root: Path | None = None) -> dict | None:
    """The three methods and three seeds of one fold, or None when a run is missing."""
    out = {}
    for m in METHODS:
        runs = []
        for s in SEEDS:
            rel = run_rel(m, fold, s)
            r = J.load_run(rel, DATASET, s, "heldout", root)
            if r is None:
                return None
            check_lobo_run(rel, fold, r, root)
            runs.append(r)
        base = runs[0]["cfg"]
        for r in runs[1:]:
            if r["cfg"] != base:
                keys = sorted(k for k in set(base) | set(r["cfg"]) if base.get(k) != r["cfg"].get(k))
                raise SystemExit(f"fold {fold} {m}: the training config differs between seeds: {keys}")
        out[m] = runs
    return out


def check_lobo_run(rel: str, fold: str, r: dict, root: Path | None = None) -> None:
    d = (root or REPO / "results") / rel
    m = json.loads((d / "metrics.json").read_text())
    if m.get("fold") != fold_batch(fold):
        raise SystemExit(f"{rel}: fold in metrics.json is {m.get('fold')}, expected {fold_batch(fold)}")
    ov = (r["cfg"].get("split_override") or {})
    want = {"val_batch": VAL_BATCH, "heldout_batch": fold_batch(fold), "exclude_sources": EXCLUDE}
    got = {k: ov.get(k) for k in want}
    if got != want:
        raise SystemExit(f"{rel}: split_override is {got}, expected {want}")


def fold_stats(runs: dict[str, list[dict]], fold: str, n_boot: int, rng_seed: int, ci: float) -> dict:
    out: dict = {"fold": fold_batch(fold), "stages": {}}
    fid = int(fold)
    for stage in STAGES:
        st: dict = {"methods": {}, "diff": {}}
        for metric, key in (("r10", "r10"), ("map", "map")):
            series = {m: [r[stage][key] for r in runs[m]] for m in METHODS}
            X, units = J.unit_matrix(series, f"fold {fold} {stage} {metric}")
            for m in METHODS:
                if X[m].shape[0] != 3:
                    raise SystemExit(f"fold {fold} {m} {metric}: {X[m].shape[0]} seeds, expected 3")
            pt = {m: J.point(X[m]) for m in METHODS}
            boot = J.hier_boot(X, n_boot, [rng_seed, J.DATASET_ID[DATASET], J.METRIC_ID[metric], fid])
            for m in METHODS:
                cell = st["methods"].setdefault(m, {})
                cell[metric] = {"point": pt[m], **(J.mean_sd([float(np.nanmean(x)) for x in X[m]]) or {})}
            for a, b in PAIRS:
                st["diff"].setdefault(f"{a}-{b}", {})[metric] = J.sup_ci(boot, pt, a, b, ci)
            st.setdefault("n_units", {})[metric] = len(units)
        out["stages"][stage] = st
    return out


def sign_summary(folds: list[dict], stage: str = "post_harmony", metric: str = "r10") -> dict:
    """Count, over the folds, the sign of each difference and the intervals that exclude 0."""
    out = {}
    for a, b in PAIRS:
        d = [f["stages"][stage]["diff"][f"{a}-{b}"][metric] for f in folds]
        out[f"{a}-{b}"] = {
            "n_folds": len(d),
            "n_positive": sum(x["diff"] > 0 for x in d),
            "n_negative": sum(x["diff"] < 0 for x in d),
            "n_ci_above_zero": sum(x["ci"][0] > 0 for x in d),
            "n_ci_below_zero": sum(x["ci"][1] < 0 for x in d),
            "diffs": [x["diff"] for x in d],
        }
    return out


def _f(x, nd=4, sign=False) -> str:
    if x is None:
        return "--"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ms(c: dict) -> str:
    return f"{_f(c['mean'])} ± {_f(c['sd'])}"


def _ci(c: dict) -> str:
    return f"{_f(c['diff'], sign=True)} [{_f(c['ci'][0], sign=True)}, {_f(c['ci'][1], sign=True)}]"


def summary_md(res: dict) -> list[str]:
    cfg = res["config"]
    L = [f"# RxRx1 LOBO (leave-one-batch-out), reported only", "",
         "These results are reported only and change no verdict.", "",
         f"- Folds: {', '.join(fold_batch(f) for f in FOLDS)} (validation {VAL_BATCH}; "
         f"the test batch {', '.join(EXCLUDE)} is neither a fold nor training data)",
         f"- Methods: {', '.join(TEX[m] for m in METHODS)}; seeds {', '.join(map(str, SEEDS))}; "
         f"hyperparameters as in the judged runs",
         f"- CI: hierarchical bootstrap within each fold, {cfg['n_boot']} resamples, two-sided {cfg['ci'] * 100:.0f}%",
         f"- Each fold trains on eight batches, one fewer than the judged runs, so absolute levels are not comparable with them.", ""]
    if res["missing_folds"]:
        L += [f"> Unfinished folds: {', '.join(fold_batch(f) for f in res['missing_folds'])}", ""]
    for stage in STAGES:
        L += [f"## {'Post-Harmony' if stage == 'post_harmony' else 'Pre-Harmony'}", "",
              "| Fold | Method | R@10 (three seeds) | mAP (three seeds) |", "| --- | --- | --- | --- |"]
        for f in res["folds"]:
            for m in METHODS:
                c = f["stages"][stage]["methods"][m]
                L.append(f"| {f['fold']} | {TEX[m]} | {_ms(c['r10'])} | {_ms(c['map'])} |")
        L += ["", "| Fold | Comparison | Δ R@10 [95% CI] | Δ mAP [95% CI] |", "| --- | --- | --- | --- |"]
        for f in res["folds"]:
            for a, b in PAIRS:
                d = f["stages"][stage]["diff"][f"{a}-{b}"]
                L.append(f"| {f['fold']} | {TEX[a]} − {TEX[b]} | {_ci(d['r10'])} | {_ci(d['map'])} |")
        L.append("")
    if res["folds"]:
        L += ["## Sign across folds", "",
              "| Comparison | Folds | Δ > 0 | Δ < 0 | CI above 0 | CI below 0 |", "| --- | --- | --- | --- | --- | --- |"]
        for k, v in res["sign"].items():
            a, b = k.split("-", 1) if k.count("-") == 1 else (k.split("-")[0], "-".join(k.split("-")[1:]))
            L.append(f"| {TEX[a]} − {TEX[b]} | {v['n_folds']} | {v['n_positive']} | {v['n_negative']} "
                     f"| {v['n_ci_above_zero']} | {v['n_ci_below_zero']} |")
        L += ["", "The counts describe the folds; they are not a pooled test.", ""]
    return L


def per_run_csv(res: dict, out: Path) -> None:
    rows = [["fold", "method", "seed", "stage", "r10", "map", "run"]]
    for f in res["folds"]:
        for stage in STAGES:
            for m in METHODS:
                c = f["stages"][stage]["methods"][m]
                for i, s in enumerate(SEEDS):
                    rows.append([f["fold"], m, s, stage, f"{c['r10']['seeds'][i]:.6f}",
                                 f"{c['map']['seeds'][i]:.6f}", run_rel(m, f["fold"].split("-")[-1], s)])
    with (out / "per_run.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/E7lobo/report")
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--allow-partial", action="store_true", help="report the finished folds only")
    a = ap.parse_args()

    folds, missing = [], []
    for f in FOLDS:
        runs = load_fold(f, a.results_root)
        if runs is None:
            missing.append(f)
            continue
        folds.append(fold_stats(runs, f, a.n_boot, a.rng_seed, a.ci))
    if missing and not a.allow_partial:
        raise SystemExit(f"no results for {', '.join(fold_batch(f) for f in missing)}; "
                         f"use --allow-partial for the finished folds")
    res = {"rule": RULE, "dataset": DATASET, "config": {"n_boot": a.n_boot, "rng_seed": a.rng_seed, "ci": a.ci,
                                                       "folds": list(FOLDS), "methods": list(METHODS),
                                                       "seeds": list(SEEDS), "val_batch": VAL_BATCH,
                                                       "exclude_sources": EXCLUDE},
           "folds": folds, "missing_folds": missing,
           "sign": sign_summary(folds) if folds else {}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lobo.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (a.out / "summary.md").write_text("\n".join(summary_md(res)) + "\n", encoding="utf-8")
    per_run_csv(res, a.out)
    info = run_info.collect(__file__, None, protocol="P-strict", fold=None, dataset=DATASET,
                            method="lobo_report", view="C")
    (a.out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(folds)} folds written to {a.out}")
    if missing:
        print(f"missing folds: {', '.join(fold_batch(f) for f in missing)}")


if __name__ == "__main__":
    main()
