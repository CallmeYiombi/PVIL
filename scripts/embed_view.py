"""View intervention at test time: re-embed the development crops with a trained best.pt under a
different input view.

Run: source scripts/env.sh && CUDA_VISIBLE_DEVICES=2 python scripts/embed_view.py configs/E2/a1_n_rxrx3_core.yaml --view S
      → python scripts/evaluate.py configs/E2/a1_n_rxrx3_core.yaml --split val --input-view S
Output: <embeddings_dir>/<exp>/<method>/<dataset>/seed<k>/cells_in<VIEW>.npy and cells_in<VIEW>_info.json
For P-strict only: it embeds the development crops train.py used, that is every batch but the
held-out one, in the order of cells_index.npy, and never reads the held-out batch.
The model is built with the same functions as embed_heldout.py uses, that is
pvil.eval.heldout.build_inference_model and load_image_weights, for every method.
The corresponding held-out embeddings come from embed_heldout.py --input-view.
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
from pvil.eval.heldout import build_inference_model, check_saved_config, load_image_weights  # noqa: E402
from pvil.models.infer import embed_cells  # noqa: E402
from train import load_config  # noqa: E402

TEST_VIEWS = ("C", "N", "S", "CD", "SD")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--view", choices=TEST_VIEWS, required=True)
    ap.add_argument("--smoke", action="store_true", help="use the output of train.py --max-steps (seed<k>_smoke)")
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    if cfg.protocol != "P-strict":
        raise ValueError("the view intervention applies to P-strict runs only, which do not touch the held-out batch")
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / (f"seed{cfg.seed}" + ("_smoke" if args.smoke else ""))
    emb_dir = Path(cfg.paths.embeddings_dir) / rel
    saved = OmegaConf.load(REPO / cfg.paths.results_dir / rel / "config.yaml")
    check_saved_config(cfg, saved, f"{args.config} vs {rel}/config.yaml")

    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    val_batch, heldout_batch, exclude_sources = run_split(cfg, REPO)
    store = CropStore(Path(cfg.paths.crop_cache_dir) / cfg.dataset, val_batch=val_batch,
                      heldout_batch=heldout_batch, exclude_sources=exclude_sources)
    dna_idx = list(pre.channels.names).index(pre.channels.nucleus)
    idx = store.indices("dev")
    assert np.array_equal(idx, np.load(emb_dir / "cells_index.npy")), "the crop order differs from the one train.py wrote"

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
    if frozen:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = embed_cells(model, store, idx, view=args.view, dna_idx=dna_idx, size=cfg.data.input_size,
                              batch=min(512, args.batch), patch=patch)
    else:
        emb = embed_cells(model, store, idx, view=args.view, dna_idx=dna_idx, size=cfg.data.input_size,
                          batch=args.batch, patch=patch)
    if not np.isfinite(emb).all():
        raise FloatingPointError("the embeddings hold NaN or Inf")
    np.save(emb_dir / f"cells_in{args.view}.npy", emb.astype(np.float32))
    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=None, dataset=cfg.dataset,
                            method=cfg.method, view=cfg.view, input_view=args.view, embed_split="dev",
                            checkpoint=ck_info, frozen=frozen, data_version=store.meta, n_cells=int(len(emb)),
                            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), embed_sec=time.time() - t0)
    (emb_dir / f"cells_in{args.view}_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    print("saved", emb_dir / f"cells_in{args.view}.npy", emb.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
