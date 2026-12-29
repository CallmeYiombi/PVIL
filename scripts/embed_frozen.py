"""Fixed features of the published encoders (OpenPhenom, SubCell), used without any training, to
store the view embeddings of the P-strict development cells, that is every batch but the held-out
one. They are evaluated with the same evaluate.py and evaluate_cp_scib.py as every other method.

Run: source scripts/env.sh && CUDA_VISIBLE_DEVICES=<g> python scripts/embed_frozen.py configs/E1sota/subcell_frozen_jump_cp.yaml
Output: <embeddings_dir>/<experiment>/<method>/<dataset>/seed0/cells.npy and cells_index.npy, in the
format train.py writes under P-strict.
      results/<experiment>/<method>/<dataset>/seed0/config.yaml·run_info.json·timing.json
The held-out embeddings are not produced here; they are made separately once the test is unsealed.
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
from pvil.models.foundation import build_image_encoder, family_of  # noqa: E402
from pvil.models.infer import embed_cells  # noqa: E402
from train import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if not cfg.model.get("frozen", False) or cfg.protocol != "P-strict":
        raise ValueError("embed_frozen.py takes only configs with model.frozen: true and protocol: P-strict")
    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    val_batch, heldout_batch, exclude_sources = run_split(cfg, REPO)
    store = CropStore(Path(cfg.paths.crop_cache_dir) / cfg.dataset, val_batch=val_batch,
                      heldout_batch=heldout_batch, exclude_sources=exclude_sources)
    dna_idx = list(pre.channels.names).index(pre.channels.nucleus)
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / f"seed{cfg.seed}"
    out, emb_dir = REPO / cfg.paths.results_dir / rel, Path(cfg.paths.embeddings_dir) / rel
    out.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    model = build_image_encoder(cfg, store.meta["n_channels"], channel_names=list(pre.channels.names), frozen=True).cuda().eval()
    emb_idx = store.indices("dev")
    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=None, dataset=cfg.dataset, method=cfg.method,
                            view=cfg.view, smoke=False, data_version=store.meta, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                            gpu_name=torch.cuda.get_device_name(0), val_batch=val_batch, n_dev_crops=int(len(emb_idx)),
                            backbone_family=family_of(cfg.model), backbone_weights_sha256=model.weights_sha256,
                            feature_dim=int(model.feat_dim), frozen=True)
    run_info.save(out, info)
    OmegaConf.save(cfg, out / "config.yaml")
    t0 = time.time()
    patch = {"size": cfg.data.views.cd_patch_size, "inset": cfg.data.views.cd_patch_inset}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = embed_cells(model, store, emb_idx, view=cfg.view, dna_idx=dna_idx, size=cfg.data.input_size,
                          batch=args.batch, patch=patch)
    if not np.isfinite(emb).all():
        raise FloatingPointError("the embeddings hold NaN or Inf")
    np.save(emb_dir / "cells.npy", emb.astype(np.float32))
    np.save(emb_dir / "cells_index.npy", emb_idx)
    timing = {"protocol": cfg.protocol, "frozen": True, "embed_sec": time.time() - t0, "n_cells": int(len(emb_idx)),
              "feature_dim": int(emb.shape[1]), "gpu_hours_T": (time.time() - t0) / 3600}
    (out / "timing.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False))
    print(json.dumps(timing, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
