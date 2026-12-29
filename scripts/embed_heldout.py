"""Embeddings for the final P-strict evaluation: the crops of the evaluation batch are embedded with
best.pt, or with the published weights for the fixed features, exactly as train.py does it.

Run (only when unsealing): PVIL_OPEN_TEST=1 PVIL_TEST_LIST=configs/judge/test_open_E1.list CUDA_VISIBLE_DEVICES=<g> \
          python scripts/embed_heldout.py <config> --split heldout
Check without touching the test batch: python scripts/embed_heldout.py <config> --split mockval
  re-embeds the validation crops, which has to reproduce the matching rows of cells.npy exactly and so
  shows the re-embedding is deterministic.
--input-view S|N embeds under that view instead of the training view. Under heldout the fixed list has
  to hold a '<config> <view>' line. Under mockval the result has to match the corresponding rows of
  cells_in<V>.npy written by embed_view.py.
Output: <embeddings_dir>/<exp>/<method>/<dataset>/seed<k>/cells_<split>[_in<V>].npy, _index.npy and _info.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from pvil.data.dataset import CropStore  # noqa: E402
from pvil.data.splits import run_split  # noqa: E402
from pvil.eval import run_info  # noqa: E402
from pvil.eval.heldout import build_inference_model, check_open_test, check_saved_config, load_image_weights  # noqa: E402
from pvil.models.infer import embed_cells  # noqa: E402
from train import load_config  # noqa: E402

INPUT_VIEWS = ("S", "N")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", choices=["heldout", "mockval"], required=True)
    ap.add_argument("--batch", type=int, default=256, help="lowered to fit a shared GPU; inference results do not depend on it")
    ap.add_argument("--input-view", choices=INPUT_VIEWS, default=None,
                    help="the input view to use in place of the training view; the output name gains _in<V>")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    if cfg.protocol != "P-strict":
        raise ValueError("embed_heldout.py takes P-strict runs only; under P-orig train.py embeds everything")
    iv = None if args.input_view in (None, cfg.view) else args.input_view
    in_view = iv or cfg.view
    opened = check_open_test(args.config, REPO, input_view=iv) if args.split == "heldout" else None
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / f"seed{cfg.seed}"
    emb_dir = Path(cfg.paths.embeddings_dir) / rel
    saved = OmegaConf.load(REPO / cfg.paths.results_dir / rel / "config.yaml")
    check_saved_config(cfg, saved, f"{args.config} vs {rel}/config.yaml")
    dev_idx = np.load(emb_dir / "cells_index.npy")

    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    val_batch, heldout_batch, exclude_sources = run_split(cfg, REPO)
    store = CropStore(Path(cfg.paths.crop_cache_dir) / cfg.dataset, val_batch=val_batch,
                      heldout_batch=heldout_batch, exclude_sources=exclude_sources)
    assert np.array_equal(dev_idx, store.indices("dev")), "the crop order differs from the one train.py wrote"
    dna_idx = list(pre.channels.names).index(pre.channels.nucleus)
    idx = store.indices("heldout", allow_test=True) if args.split == "heldout" else store.indices("val")

    frozen = bool(cfg.model.get("frozen", False))
    model = build_inference_model(cfg, store.meta["n_channels"], list(pre.channels.names)).cuda()
    ck_info = None
    if not frozen:
        ck_path = Path(cfg.paths.ckpt_dir) / rel / "best.pt"
        ck = torch.load(ck_path, map_location="cuda")
        load_image_weights(model, ck["state"])
        ck_info = {"path": str(ck_path), "epoch": ck["epoch"], "val_r1": ck["val_r1"]}
    model.eval()
    patch = {"size": cfg.data.views.cd_patch_size, "inset": cfg.data.views.cd_patch_inset}
    with torch.no_grad():
        if frozen:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb = embed_cells(model, store, idx, view=in_view, dna_idx=dna_idx, size=cfg.data.input_size,
                                  batch=min(512, args.batch), patch=patch)
        else:
            emb = embed_cells(model, store, idx, view=in_view, dna_idx=dna_idx, size=cfg.data.input_size,
                              batch=args.batch, patch=patch)
    if not np.isfinite(emb).all():
        raise FloatingPointError("the embeddings hold NaN or Inf")
    stem = f"cells_{args.split}" + ("" if iv is None else f"_in{iv}")
    np.save(emb_dir / f"{stem}.npy", emb.astype(np.float32))
    np.save(emb_dir / f"{stem}_index.npy", idx)
    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=None, dataset=cfg.dataset,
                            method=cfg.method, view=cfg.view, input_view=in_view, embed_split=args.split,
                            checkpoint=ck_info, frozen=frozen, test_list=opened, data_version=store.meta,
                            n_cells=int(len(idx)), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                            embed_sec=time.time() - t0)
    (emb_dir / f"{stem}_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    print("saved", emb_dir / f"{stem}.npy", emb.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
