"""Post-processing and evaluation, under the fixed evaluation rules. This is the final evaluation
script, the one that reads the held-out batch.

Run: source scripts/env.sh && python scripts/evaluate.py configs/E0/dino_c_rxrx1.yaml [--null-size 10000] [--split val]
     [--input-view S]   for the view intervention at test time; scripts/embed_view.py writes
     cells_in<VIEW>.npy first.
--split heldout, the default: the queries are the held-out batch. Under P-orig that is the whole
  embedding written by train.py; under P-strict it is the development embedding together with the
  held-out embedding of embed_heldout.py, which needs PVIL_OPEN_TEST=1 and the fixed list. The gallery
  is every other batch, that is training and validation.
--split mockheldout checks the P-strict path without touching the test batch: the validation batch
  becomes the evaluation batch, merged exactly as the held-out path merges
  (the embeddings of embed_heldout.py --split mockval). The result has to equal that of --split val.
--split heldout or mockheldout with --input-view S or N takes the development side from
  cells_in<V>.npy of embed_view.py and the evaluation batch from
  cells_{heldout|mockval}_in<V>.npy of embed_heldout.py --input-view V. Under heldout the fixed list has
  to hold a '<config> <V>' line. The output names gain _in<V>, as in metrics_in<V>.json.
--split val is for development under P-strict: the held-out wells are absent from the post-processing
  onwards, the queries are the validation batch and the gallery the training batches.
  Hyperparameter selection and method comparison read these values only. The output names gain _val.
Input: <embeddings_dir>/<exp>/<method>/<dataset>/seed<k>/cells.npy, written by train.py, and the crop table.
Output: results/<exp>/<method>/<dataset>/seed<k>/metrics.json and per_perturbation.csv, plus
      <embeddings_dir>/.../wells.npz holding X_well, X_pca and X_pca_harmony, with the well table in
      wells.parquet.
This script computes the cross-batch R@1 to R@10 and the replicate mAP, before and after Harmony. The CP
prediction and scIB metrics come from scripts/evaluate_cp_scib.py, which reads the same wells.npz.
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
from pvil.data.dataset import CONTROL_LABEL  # noqa: E402
from pvil.data.splits import apply_split, run_split  # noqa: E402
from pvil.eval import run_info  # noqa: E402
from pvil.eval.heldout import assemble, check_open_test  # noqa: E402
from pvil.eval.metrics import cross_batch_recall, replicate_map  # noqa: E402
from pvil.eval.postprocess import postprocess, well_mean  # noqa: E402

HELDOUT_INPUT_VIEWS = ("S", "N")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--null-size", type=int, default=None, help="defaults to eval.map.null_size of the config")
    ap.add_argument("--smoke", action="store_true", help="evaluate the output of train.py --max-steps (seed<k>_smoke)")
    ap.add_argument("--split", choices=["heldout", "val", "mockheldout"], default="heldout")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the PVIL context component, z = [z_c ; alpha z_n]; 0 drops those columns")
    ap.add_argument("--component", choices=["cn", "c", "n"], default="cn",
                    help="which components of the retrieval embedding to use: cn for [z_c;z_n], the default, c for z_c alone, which equals --alpha 0, or n for z_n alone")
    ap.add_argument("--input-view", default=None,
                    help="the input view at test time; where it differs from the training view, cells_in<VIEW>.npy of embed_view.py is read")
    args = ap.parse_args()
    exp = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(OmegaConf.load(REPO / exp.base), exp)
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / (f"seed{cfg.seed}" + ("_smoke" if args.smoke else ""))
    out = REPO / paths.results_dir / rel
    emb_dir = Path(paths.embeddings_dir) / rel

    cells = pd.read_parquet(Path(paths.crop_cache_dir) / cfg.dataset / "cells.parquet")
    cells["label"] = cells.label.where(cells.role != "control", CONTROL_LABEL)
    ov_val, ov_heldout, ov_exclude = run_split(cfg, REPO)
    cells = apply_split(cells, ov_heldout)
    in_view = args.input_view or cfg.view
    emb = np.load(emb_dir / ("cells.npy" if in_view == cfg.view else f"cells_in{in_view}.npy"))
    sfx = ({"heldout": "", "val": "_val", "mockheldout": "_mockheldout"}[args.split] + ("" if args.alpha == 1.0 else f"_alpha{args.alpha:g}")
           + ("" if in_view == cfg.view else f"_in{in_view}") + ("" if args.component == "cn" else f"_comp{args.component}"))
    if args.component != "cn":
        if cfg.get("pvil") is None or cfg.pvil.get("dim_n") is None or args.alpha != 1.0:
            raise ValueError("--component applies to three-component PVIL runs with --alpha 1 only")
        dc = int(cfg.pvil.dim_c)
        emb = emb[:, :dc] if args.component == "c" else emb[:, dc:]
    if args.alpha != 1.0:
        if cfg.get("pvil") is None:
            raise ValueError("--alpha applies to PVIL runs only")
        last = int(cfg.pvil.dim_n if cfg.pvil.get("dim_n") is not None else cfg.pvil.dim_x)
        if args.alpha == 0:
            emb = emb[:, :emb.shape[1] - last]
        else:
            emb = emb.copy()
            emb[:, emb.shape[1] - last:] *= args.alpha
    opened = None
    if cfg.protocol == "P-strict":
        idx = np.load(emb_dir / "cells_index.npy")
        if args.split in ("heldout", "mockheldout"):
            if (args.alpha, args.component) != (1.0, "cn") or in_view not in (cfg.view, *HELDOUT_INPUT_VIEWS):
                raise ValueError("the final evaluation takes the fixed embedding (--alpha 1, --component cn) "
                                 "and either the training view or an S or N input")
            iv = None if in_view == cfg.view else in_view
            if args.split == "heldout":
                opened = check_open_test(args.config, REPO, input_view=iv)
            ev = "heldout" if args.split == "heldout" else "mockval"
            stem = f"cells_{ev}" + ("" if iv is None else f"_in{iv}")
            ev_emb, ev_idx = np.load(emb_dir / f"{stem}.npy"), np.load(emb_dir / f"{stem}_index.npy")
            if iv is not None:
                ck = [json.loads((emb_dir / f).read_text()).get("checkpoint") for f in (f"cells_in{iv}_info.json",
                                                                                        f"{stem}_info.json")]
                key = [None if c is None else (c.get("epoch"), c.get("val_r1")) for c in ck]
                if key[0] != key[1]:
                    raise ValueError(f"the development embedding (cells_in{iv}) and the evaluation batch ({stem}) come from different checkpoints: {key}")
            if args.split == "mockheldout":
                keep = ~np.isin(idx, ev_idx)
                emb, idx = emb[keep], idx[keep]
            emb, idx = assemble(emb, idx, ev_emb, ev_idx)
        cells = cells.iloc[idx].reset_index(drop=True)
        if args.split == "heldout":
            assert cells.is_heldout_batch.any() and set(np.flatnonzero(cells.is_heldout_batch)) == set(np.flatnonzero(np.isin(idx, ev_idx)))
        else:
            assert not cells.is_heldout_batch.any()
    elif args.split in ("val", "mockheldout"):
        raise ValueError(f"--split {args.split} applies to P-strict runs only")
    assert len(emb) == len(cells)
    if ov_exclude:
        assert not cells.source.astype(str).isin(ov_exclude).any(), f"an excluded batch entered the evaluation: {ov_exclude}"
    if args.split in ("val", "mockheldout"):
        cells["is_heldout_batch"] = cells.source.astype(str) == str(ov_val)
        assert cells.is_heldout_batch.any()

    x_well, meta = well_mean(emb, cells)
    pp = postprocess(x_well, meta, batch_col="source", pca_dim=cfg.postprocess.pca_dim,
                     harmony=OmegaConf.to_container(cfg.postprocess.harmony))
    np.savez(emb_dir / f"wells{sfx}.npz", X_well=x_well, X_pca=pp["X_pca"], X_pca_harmony=pp["X_pca_harmony"])
    meta.to_parquet(emb_dir / f"wells{sfx}.parquet", index=False)

    null = args.null_size or cfg.eval.map.null_size
    metrics, per = {}, []
    for key, x in (("pre_harmony", pp["X_pca"]), ("post_harmony", pp["X_pca_harmony"])):
        rec, rec_pp = cross_batch_recall(x, meta, cfg.eval.recall_k, allow_test=True)
        mp, mp_pp = replicate_map(x, meta, null_size=null, alpha=cfg.eval.map.alpha, seed=cfg.seed, allow_test=True)
        metrics[key] = {"recall": rec, "replicate_map": mp}
        per.append(rec_pp.merge(mp_pp[["label", "mean_average_precision", "corrected_p_value"]], on="label", how="outer")
                   .assign(stage=key))
        print(key, {k: round(v, 4) for k, v in rec.items() if k.startswith("R@")}, "mAP", round(mp["mAP"], 4), flush=True)
    pd.concat(per).to_csv(out / f"per_perturbation{sfx}.csv", index=False)

    fold = ov_heldout
    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=fold, dataset=cfg.dataset,
                            method=cfg.method, map_null_size=null, eval_split=args.split)
    result = {"protocol": cfg.protocol, "fold": fold, "seed": cfg.seed, "git_hash": info["git_hash"],
              "config_path": args.config, "dataset": cfg.dataset, "method": cfg.method, "view": cfg.view,
              "eval_split": args.split, "alpha": args.alpha, "component": args.component, "input_view": in_view,
              "metrics": metrics, "not_measured": ["cp_prediction", "scib"], "measured_by": {"cp_prediction": "scripts/evaluate_cp_scib.py", "scib": "scripts/evaluate_cp_scib.py"}, "postprocess": pp["info"],
              "n_wells_by_role": meta.role.value_counts().to_dict(), "run_info": info}
    if opened is not None:
        result["test_list"] = opened
    (out / f"metrics{sfx}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print("saved", out / f"metrics{sfx}.json")


if __name__ == "__main__":
    main()
