"""Reported only, and not part of any verdict or selection: the numerical sensitivity of the
post-Harmony judged R@10.

Harmony (harmonypy 0.2.0, as fixed) is deterministic for a given input, but an input that differs by as
little as 1e-5 can take a different path to convergence and change the post-Harmony R@10. For
instance, re-embedding one run in bf16 gave 0.2514 against 0.2568.
For each run, N(0, sigma^2) noise is added K times to the stored well embeddings (X_well) and the fixed
post-processing (sphering, then Harmony) and R@10 are recomputed.
The judged R@10 follows the fixed definition, except that on the JUMP-CP validation batch it is the
macro over the TARGET2 query perturbations.
Run: python scripts/diag_harmony_sensitivity.py --split val --out results/E1judge/val_3ds/harmony_sensitivity.json
     (--split heldout applies once the test is unsealed, with PVIL_OPEN_TEST=1)
     --datasets rxrx3_core restricts the run to some of the datasets of the config; the default is all
     of them.
        --config configs/judge/E1_3seed_3ds.yaml --datasets rxrx3_core
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from pvil.eval.metrics import cross_batch_recall  # noqa: E402
from pvil.eval.postprocess import postprocess  # noqa: E402
from diag_jump_target2 import target2_flags  # noqa: E402


def judge_r10(x, meta, k, t2, ds, split):
    _, pp = cross_batch_recall(x, meta, k, allow_test=True)
    s = pp.set_index("label")["R@10"].dropna()
    if ds == "jump_cp" and split == "val":
        s = s[t2.reindex(s.index).fillna(False).to_numpy()]
    return float(s.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/judge/E1_3seed.yaml")
    ap.add_argument("--split", choices=["val", "heldout"], required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=1e-5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=None, help="some of the datasets of the config; the default is all")
    args = ap.parse_args()
    if args.split == "heldout" and os.environ.get("PVIL_OPEN_TEST") != "1":
        raise SystemExit("--split heldout applies only once the test is unsealed, with PVIL_OPEN_TEST=1")
    J = yaml.safe_load(open(REPO / args.config))
    paths = OmegaConf.to_container(OmegaConf.load(REPO / "configs/paths.yaml"), resolve=True)
    base = OmegaConf.load(REPO / "configs/base_cpbg.yaml")
    harmony, kk = OmegaConf.to_container(base.postprocess.harmony), base.eval.recall_k
    t2 = target2_flags()
    sfx = "_val" if args.split == "val" else ""
    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() else {"split": args.split, "k": args.k, "sigma": args.sigma, "runs": {}}
    bad = [d for d in (args.datasets or []) if d not in J["datasets"]]
    if bad:
        raise SystemExit(f"--datasets {bad} is not among the config datasets {J['datasets']}")
    for ds in (args.datasets or J["datasets"]):
        for m, rels in J["runs"][ds].items():
            if rels is None:
                raise SystemExit(f"{ds} {m}: the run path is a placeholder and does not exist")
            for rel in rels:
                if rel in res["runs"]:
                    continue
                e = Path(paths["embeddings_dir"]) / rel
                w = np.load(e / f"wells{sfx}.npz")
                meta = pd.read_parquet(e / f"wells{sfx}.parquet")
                x0 = w["X_well"]
                ref = judge_r10(w["X_pca_harmony"], meta, kk, t2, ds, args.split)
                vals = []
                for s in range(1, args.k + 1):
                    x = x0 + np.random.default_rng(s).normal(0.0, args.sigma, x0.shape)
                    pp = postprocess(x, meta, batch_col="source", pca_dim=None, harmony=harmony)
                    vals.append(judge_r10(pp["X_pca_harmony"], meta, kk, t2, ds, args.split))
                res["runs"][rel] = {"dataset": ds, "method": m, "stored": ref, "perturbed": vals,
                                    "sd": float(np.std(vals, ddof=1)), "max_abs_dev": float(np.max(np.abs(np.array(vals) - ref)))}
                print(ds, m, rel, f"stored {ref:.4f}", "perturbed", [round(v, 4) for v in vals], flush=True)
                out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    summ = {}
    for r in res["runs"].values():
        summ.setdefault(f"{r['dataset']}|{r['method']}", []).append(r["sd"])
    res["summary_mean_sd"] = {k: float(np.mean(v)) for k, v in summ.items()}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, v in res["summary_mean_sd"].items():
        print(f"{k}: mean within-run SD {v:.4f}")


if __name__ == "__main__":
    main()
