"""CP feature prediction and scIB, computed from the well embeddings evaluate.py stored, before and
after Harmony.

Run: source scripts/env.sh && python scripts/evaluate_cp_scib.py configs/E0/dino_c_rxrx3_core.yaml [--split val] [--skip-scib]
Input: <embeddings_dir>/.../wells{sfx}.npz and .parquet from evaluate.py, and
<cp_features_dir>/<dataset>/wells.parquet from compute_cp_features.py.
Output: results/.../metrics_cp_scib{sfx}.json and cp_per_feature{sfx}.csv
--split has the meaning it has in evaluate.py; is_heldout_batch of the well table marks the evaluation
batch, be it the held-out or the validation one.
The feature filter, that is the NaN fraction and zero variance over the controls, is computed from the
wells of the embedding table alone; under --split val there are no held-out wells among them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.eval import run_info  # noqa: E402
from pvil.eval.cp_features import filter_features  # noqa: E402
from pvil.eval.cp_predict import cp_prediction, normalize_targets, split_masks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--smoke", action="store_true", help="evaluate the output of train.py --max-steps (seed<k>_smoke)")
    ap.add_argument("--split", choices=["heldout", "val", "mockheldout"], default="heldout")
    ap.add_argument("--alpha", type=float, default=1.0, help="read the well embeddings written by evaluate.py --alpha")
    ap.add_argument("--skip-scib", action="store_true")
    ap.add_argument("--skip-cp", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=16, help="processes used for the scIB nearest-neighbour search")
    ap.add_argument("--max-kmeans-gb", type=float, default=250.0,
                    help="skip scIB when the expected KMeans memory on CPU, in GB, exceeds this value")
    args = ap.parse_args()
    exp = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(OmegaConf.load(REPO / exp.base), exp)
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / (f"seed{cfg.seed}" + ("_smoke" if args.smoke else ""))
    out = REPO / paths.results_dir / rel
    emb_dir = Path(paths.embeddings_dir) / rel
    sfx = {"heldout": "", "val": "_val", "mockheldout": "_mockheldout"}[args.split] + ("" if args.alpha == 1.0 else f"_alpha{args.alpha:g}")
    if args.split in ("val", "mockheldout") and cfg.protocol != "P-strict":
        raise ValueError(f"--split {args.split} applies to P-strict runs only")
    opened = None
    if args.split == "heldout" and cfg.protocol == "P-strict":
        from pvil.eval.heldout import check_open_test
        opened = check_open_test(args.config, REPO)

    w = np.load(emb_dir / f"wells{sfx}.npz")
    meta = pd.read_parquet(emb_dir / f"wells{sfx}.parquet")
    if args.split in ("val", "mockheldout"):
        assert not meta.is_heldout_batch.astype(bool).all()
    xs = {"pre_harmony": w["X_pca"], "post_harmony": w["X_pca_harmony"]}
    result = {"protocol": cfg.protocol, "fold": None, "seed": cfg.seed, "config_path": args.config,
              "dataset": cfg.dataset, "method": cfg.method, "view": cfg.view, "eval_split": args.split,
              "alpha": args.alpha, "wells_file": str(emb_dir / f"wells{sfx}.npz")}
    if opened is not None:
        result["test_list"] = opened
    timing = {}

    if not args.skip_cp:
        t0 = time.time()
        cp_dir = Path(paths.cp_features_dir) / cfg.dataset
        cp = pd.read_parquet(cp_dir / "wells.parquet").set_index("well_key")
        missing = ~meta.well_key.isin(cp.index)
        assert not missing.any(), f"{int(missing.sum())} wells have no CP features"
        cp = cp.loc[meta.well_key]
        feat_cols = json.loads((cp_dir / "columns.json").read_text())
        y = cp[feat_cols].to_numpy(np.float64)
        pcfg = cfg.eval.cp_prediction
        keep, filt = filter_features(y, (meta.role == "control").to_numpy(), pcfg.max_nan_frac)
        y, kept_cols = y[:, keep], [c for c, k in zip(feat_cols, keep) if k]
        tn = pcfg.target_norm
        ref_kind = tn.ref[cfg.dataset]
        ref = (meta.role == "control").to_numpy() if ref_kind == "control" else np.ones(len(meta), bool)
        y = normalize_targets(y, meta[tn.group_col].astype(str).to_numpy(), ref)
        train, test = split_masks(meta)
        cp_res, per = {"filter": filt, "target_norm": {"group_col": tn.group_col, "ref": ref_kind}}, []
        for stage, x in xs.items():
            s, r, use = cp_prediction(x, y, train, test, ridge_alpha=pcfg.ridge_alpha, min_train_var=pcfg.min_train_var)
            cp_res[stage] = s
            per.append(pd.DataFrame({"feature": np.array(kept_cols)[use], "pearson_r": r, "stage": stage}))
            print(stage, "CP median r", round(s["median_r"], 4), "features", s["n_features"], flush=True)
        pd.concat(per).to_csv(out / f"cp_per_feature{sfx}.csv", index=False)
        cp_info = json.loads((cp_dir / "info.json").read_text())
        cp_res["cp_features"] = {k: cp_info.get(k) for k in ("n_crops", "n_wells", "n_features", "n_crops_all_nan")}
        cp_res["cp_features"]["git_hash"] = cp_info.get("run_info", {}).get("git_hash")
        result["cp_prediction"] = cp_res
        timing["cp_sec"] = time.time() - t0

    if not args.skip_scib:
        from pvil.eval.scib import cpu_memory_block

        blocked = cpu_memory_block(len(meta), meta["label"].astype(str).nunique(), xs["pre_harmony"].shape[1],
                                   args.max_kmeans_gb)
        if blocked:
            print("scIB skipped:", blocked, flush=True)
            result["scib_skipped"] = blocked
            args.skip_scib = True

    if not args.skip_scib:
        from pvil.eval.scib import scib_scores

        t0 = time.time()
        sc = cfg.eval.scib
        result["scib"] = scib_scores(xs["pre_harmony"], xs["post_harmony"], meta, batch_col="source",
                                     label_col="label", weights=OmegaConf.to_container(sc.total_weights),
                                     pcr_pre=float(sc.pcr_comparison_pre_harmony), n_jobs=args.n_jobs)
        result["scib"]["n_wells"] = int(len(meta))
        import jax
        result["scib"]["jax"] = {"backend": jax.default_backend(), "xla_flags": os.environ.get("XLA_FLAGS")}
        for stage in ("pre_harmony", "post_harmony"):
            r = result["scib"][stage]
            print(stage, "scIB batch", round(r["batch"], 4), "bio", round(r["bio"], 4), "total", round(r["total"], 4),
                  flush=True)
        timing["scib_sec"] = time.time() - t0

    prev = out / f"metrics_cp_scib{sfx}.json"
    if prev.exists():
        old = json.loads(prev.read_text())
        for key, skipped in (("scib", args.skip_scib), ("cp_prediction", args.skip_cp)):
            if skipped and key in old:
                result[key] = old[key]
    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=None, dataset=cfg.dataset,
                            method=cfg.method, eval_split=args.split)
    result.update(git_hash=info["git_hash"], timing=timing, run_info=info)
    (out / f"metrics_cp_scib{sfx}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print("saved", out / f"metrics_cp_scib{sfx}.json")


if __name__ == "__main__":
    main()
