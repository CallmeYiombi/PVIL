"""Embed the RxRx3-core compound crops with a trained best.pt, for the drug-target-interaction
analysis, which is reported only.

It is not part of any verdict. The model and the view are built exactly as train.py and embed_view.py
build them, from cfg.view and the same inference-model builder.
The crops are those of the compound wells built by configs/preprocess/rxrx3_core_compound.yaml. The
sealed CRISPR plate is not among them at all, the compound plates having their own numbering.

Run: source scripts/env.sh && CUDA_VISIBLE_DEVICES=0 python scripts/embed_compound.py <run config>
Output: <embeddings_dir>/<exp>/<method>/<dataset>/seed<k>/cells_compound.npy and cells_compound_info.json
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
from pvil.eval import run_info  # noqa: E402
from pvil.eval.heldout import build_inference_model, check_saved_config, load_image_weights  # noqa: E402
from pvil.models.infer import embed_cells  # noqa: E402
from train import load_config  # noqa: E402

CACHE_NAME = "rxrx3_core_compound"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    if cfg.dataset != "rxrx3_core":
        raise ValueError("the compound crops are only used with an RxRx3-core run")
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / f"seed{cfg.seed}"
    emb_dir = Path(cfg.paths.embeddings_dir) / rel
    saved = OmegaConf.load(REPO / cfg.paths.results_dir / rel / "config.yaml")
    check_saved_config(cfg, saved, f"{args.config} vs {rel}/config.yaml")

    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    store = CropStore(Path(cfg.paths.crop_cache_dir) / CACHE_NAME, val_batch=None)
    if store.cells.is_heldout_batch.any():
        raise ValueError("a compound crop is marked as held out")
    dna_idx = list(pre.channels.names).index(pre.channels.nucleus)
    idx = store.cells.crop_index.to_numpy()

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
            emb = embed_cells(model, store, idx, view=cfg.view, dna_idx=dna_idx, size=cfg.data.input_size,
                              batch=min(512, args.batch), patch=patch)
    else:
        emb = embed_cells(model, store, idx, view=cfg.view, dna_idx=dna_idx, size=cfg.data.input_size,
                          batch=args.batch, patch=patch)
    if not np.isfinite(emb).all():
        raise FloatingPointError("the embeddings hold NaN or Inf")
    np.save(emb_dir / "cells_compound.npy", emb.astype(np.float32))
    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=None, dataset=cfg.dataset,
                            method=cfg.method, view=cfg.view, input_view=cfg.view, embed_split="compound",
                            checkpoint=ck_info, frozen=frozen, data_version=store.meta, n_cells=int(len(emb)),
                            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), embed_sec=time.time() - t0)
    (emb_dir / "cells_compound_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    print("saved", emb_dir / "cells_compound.npy", emb.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
