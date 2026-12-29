"""Data for the paper figure: the R@k curve of cross-batch retrieval on the held-out batch, for
k = 1 to kmax.

The fixed post-processing output of the judged runs (X_pca_harmony of wells.npz) goes straight into the
fixed evaluation function (cross_batch_recall).
Nothing is embedded again and no held-out crop is read. The value at k = 10 has to equal the judged
R@10 of the main table, and that comparison is written into the output.

Methods: PVIL, the control encoder, and per dataset the strongest baseline and the strongest published
backbone, read from the roles in delta_r10.json rather than chosen by hand.
Where the strongest published backbone is the control itself, no separate row is drawn.
The per-seed points come from the held-out R@10 of each judged run, read from its metrics.json.
The per-perturbation panel averages per_perturbation.csv (post-Harmony R@10) of the same runs over
three seeds and takes PVIL minus the control for each perturbation.

Run (for reporting, once the test is unsealed):
  source scripts/env.sh && PVIL_OPEN_TEST=1 python scripts/build_recall_curve.py \
      --judge configs/judge/E1_3seed_3ds.yaml --delta results/figdata/heldout_3ds/delta_r10.json \
      --out results/figdata/heldout_3ds --kmax 100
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval.metrics import cross_batch_recall  # noqa: E402

DS_TEX = {"rxrx1": "RxRx1", "jump_cp": "JUMP-CP", "rxrx3_core": "RxRx3-core"}
STRONGEST_ROLE = "strongest baseline"
SOTA_ROLE = "strongest published backbone"
EPS = 1e-9
METHOD_TEX = {"A1-C": "control", "B2": "view mixing", "B4": "conditional adversarial",
              "C1": "DANN", "C2": "Deep CORAL", "OpenPhenom-C": "OpenPhenom", "SubCell-C": "SubCell"}


def strongest(delta: dict, dataset: str, role: str = STRONGEST_ROLE) -> str:
    """Read the key of the strongest baseline of a dataset from the roles of delta_r10.json; the first
    token of the comparator is the judge-config key."""
    hits = [r["comparator"].split()[0] for r in delta["rows"]
            if r["dataset"] == DS_TEX[dataset] and role in r["role"]]
    if len(hits) != 1:
        raise SystemExit(f"{dataset}: {role} is not unique: {hits}")
    return hits[0]


def per_pert_r10(runs: list[str]) -> pd.Series:
    """Average the post-Harmony R@10 of per_perturbation.csv over the seeds, per perturbation."""
    d = pd.concat([pd.read_csv(REPO / "results" / r / "per_perturbation.csv") for r in runs])
    d = d[(d.stage == "post_harmony") & d["R@10"].notna()]
    return d.groupby("label")["R@10"].mean()


def curve(emb_dir: Path, run: str, kmax: int) -> tuple[np.ndarray, int, int]:
    d = emb_dir / run
    x = np.load(d / "wells.npz")["X_pca_harmony"]
    meta = pd.read_parquet(d / "wells.parquet")
    res, _ = cross_batch_recall(x, meta, ks=range(1, kmax + 1), allow_test=True)
    return (np.array([res[f"R@{k}"] for k in range(1, kmax + 1)]),
            res["n_query_wells"], res["n_query_perts"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="configs/judge/E1_3seed_3ds.yaml")
    ap.add_argument("--delta", default="results/figdata/heldout_3ds/delta_r10.json")
    ap.add_argument("--out", default="results/figdata/heldout_3ds")
    ap.add_argument("--kmax", type=int, default=100)
    args = ap.parse_args()
    if os.environ.get("PVIL_OPEN_TEST") != "1":
        raise SystemExit("this reads the held-out embeddings; run it with PVIL_OPEN_TEST=1 once the test is unsealed")

    judge = OmegaConf.load(REPO / args.judge)
    delta = json.loads((REPO / args.delta).read_text(encoding="utf-8"))
    emb_dir = Path(OmegaConf.load(REPO / "configs/paths.yaml").embeddings_dir)
    pvil = str(judge.pvil)

    rows = []
    for ds in judge.datasets:
        ds = str(ds)
        order = [(pvil, "PVIL"), (str(judge.control), METHOD_TEX[str(judge.control)]),
                 (strongest(delta, ds), METHOD_TEX[strongest(delta, ds)])]
        sota = strongest(delta, ds, SOTA_ROLE)
        if sota not in [k for k, _ in order]:
            order.append((sota, METHOD_TEX[sota]))
        for key, name in order:
            runs = [str(r) for r in judge.runs[ds][key]]
            ys, nq, npert = [], set(), set()
            for r in runs:
                y, q, p = curve(emb_dir, r, args.kmax)
                ys.append(y)
                nq.add(q)
                npert.add(p)
            y = np.stack(ys)
            rows.append({"dataset": DS_TEX[ds], "method": key, "name": name,
                         "role": {pvil: "pvil", str(judge.control): "control",
                                  strongest(delta, ds): "strongest"}.get(key, "sota"),
                         "k": list(range(1, args.kmax + 1)),
                         "mean": [round(float(v), 6) for v in y.mean(0)],
                         "sd": [round(float(v), 6) for v in y.std(0, ddof=0)],
                         "seeds": len(runs), "runs": runs,
                         "n_query_wells": sorted(nq), "n_query_perts": sorted(npert),
                         "r10_mean": round(float(y[:, 9].mean()), 6), "r10_sd": round(float(y[:, 9].std(0, ddof=0)), 6)})
            print(f"{DS_TEX[ds]:11s} {key:12s} R@1 {y[:, 0].mean():.3f}  R@10 {y[:, 9].mean():.4f} "
                  f"± {y[:, 9].std(ddof=0):.4f}  R@{args.kmax} {y[:, -1].mean():.3f}")

    percomp = []
    for ds in judge.datasets:
        ds = str(ds)
        a = per_pert_r10([str(r) for r in judge.runs[ds][pvil]])
        b = per_pert_r10([str(r) for r in judge.runs[ds][str(judge.control)]])
        t = pd.concat({"pvil": a, "control": b}, axis=1).dropna()
        d = (t.pvil - t.control).to_numpy()
        percomp.append({"dataset": DS_TEX[ds], "n": int(len(d)),
                        "better": int((d > EPS).sum()), "tie": int((abs(d) <= EPS).sum()), "worse": int((d < -EPS).sum()),
                        "mean": round(float(d.mean()), 6), "median": round(float(np.median(d)), 6),
                        "control": [round(float(v), 6) for v in t.control],
                        "pvil": [round(float(v), 6) for v in t.pvil]})
        print(f"{DS_TEX[ds]:11s} {len(d):4d} perturbations | PVIL ahead {percomp[-1]['better']:4d} tied {percomp[-1]['tie']:4d} "
              f"behind {percomp[-1]['worse']:4d} | mean diff {d.mean():+.4f}")

    points = []
    for ds in judge.datasets:
        ds = str(ds)
        for key in judge.runs[ds]:
            runs = [str(r) for r in judge.runs[ds][key]]
            ys = []
            for r in runs:
                f = REPO / "results" / r / "metrics.json"
                if not f.exists():
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                assert d.get("eval_split") == "heldout" and d["postprocess"].get("pca_dim") is None, f
                ys.append(float(d["metrics"]["post_harmony"]["recall"]["R@10"]))
            if not ys:
                continue
            points.append({"dataset": DS_TEX[ds], "method": key,
                           "name": "PVIL" if key == pvil else METHOD_TEX[key],
                           "role": "pvil" if key == pvil else ("control" if key == str(judge.control)
                                                               else ("strongest" if key == strongest(delta, ds) else "")),
                           "seeds": [round(v, 6) for v in ys], "mean": round(float(np.mean(ys)), 6),
                           "sd": round(float(np.std(ys, ddof=0)), 6), "runs": runs})
        print(f"{DS_TEX[ds]:11s} loaded {len([q for q in points if q['dataset'] == DS_TEX[ds]])} per-seed points")

    out = REPO / args.out / "recall_curve.json"
    out.write_text(json.dumps({"rows": rows, "percomp": percomp, "points": points, "meta": [
        {"label": "source", "value": "wells.npz of the judged runs (X_pca_harmony)"},
        {"label": "judge", "value": args.judge},
        {"label": "metric", "value": "cross_batch_recall(X_pca_harmony, allow_test=True), cosine, perturbation macro"},
        {"label": "percomp", "value": "results/<run>/per_perturbation.csv, stage=post_harmony, R@10, mean of three seeds"},
        {"label": "points", "value": "results/<run>/metrics.json, metrics.post_harmony.recall.R@10, per seed"},
        {"label": "kmax", "value": str(args.kmax)},
    ]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
