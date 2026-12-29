"""Shared inference helpers: embedding of crops and validation image-to-perturbation R@1."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from pvil.data.dataset import CropStore
from pvil.data.views import build_batch


@torch.no_grad()
def embed_cells(model, store: CropStore, idx: np.ndarray, *, view: str, dna_idx: int, size: int,
                batch: int = 1024, device="cuda", patch: dict | None = None, layer: str = "head") -> np.ndarray:
    """Embed the crops in the order of idx, without augmentation.

    layer: head = the 128-dimensional projection used for evaluation | cls = the backbone CLS token
           | intensity = per-channel mean and standard deviation of the raw crop before the view
             is applied, which needs no model
    """
    if layer not in ("head", "cls", "intensity"):
        raise ValueError(layer)
    if model is not None:
        model.eval()
    out = []
    with_all = view == "N" and layer != "intensity"
    for a in range(0, len(idx), batch):
        img, nuc, cell, _, *ma = store.load(idx[a:a + batch], with_all=True) if with_all else store.load(idx[a:a + batch])
        if layer == "intensity":
            x = img.to(device).float() / 255.0
            out.append(torch.cat([x.mean((2, 3)), x.std((2, 3))], 1).cpu())
            continue
        dens = torch.from_numpy(store.density[idx[a:a + batch]]).to(device)
        x = build_batch(img.to(device), nuc.to(device), cell.to(device), view=view, dna_idx=dna_idx, size=size,
                        augment=None, density=dens, patch=patch, masks_all=tuple(m.to(device) for m in ma) or None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append((model(x) if layer == "head" else model.features(x)).float().cpu())
    if model is not None:
        model.train()
    return torch.cat(out).numpy()


@torch.no_grad()
def img2pert_macro_r1(z_img: np.ndarray, labels: np.ndarray, pert_encoder, n_perts: int, device="cuda") -> float:
    """For each non-control cell, whether the nearest of all perturbation embeddings is its own label,
    averaged per label and then macro-averaged."""
    keep = labels < n_perts
    zi = F.normalize(torch.from_numpy(z_img[keep]).to(device), dim=-1)
    pert_encoder.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        zp = pert_encoder()[:n_perts].float()
    pert_encoder.train()
    zp = F.normalize(zp, dim=-1)
    pred = torch.cat([(zi[a:a + 8192] @ zp.T).argmax(1) for a in range(0, len(zi), 8192)]).cpu().numpy()
    lab = labels[keep]
    hit = (pred == lab).astype(float)
    per_label = np.bincount(lab, hit, minlength=n_perts) / np.bincount(lab, minlength=n_perts).clip(1)
    return float(per_label[np.unique(lab)].mean())
