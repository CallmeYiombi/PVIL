"""Shared helpers for the final held-out evaluation under P-strict.

- Unsealing guard: held-out crops and embeddings are read only when PVIL_OPEN_TEST=1 is set and the
  config appears in the list file fixed before unsealing (PVIL_TEST_LIST).
  An input other than the training view (S or N) needs its own '<config> <view>' line in that list.
- Merging embeddings: the development embeddings written by train.py (cells.npy, cells_index.npy)
  and the held-out embeddings written by embed_heldout.py (or the mock validation ones used to
  check the path) are merged in crop-index order.
- Inference model: the encoder is built exactly as train.py builds it (build_image_encoder for the
  baselines and the published models, PVILEncoder for PVIL, frozen for fixed features) and the
  trainable parameters of best.pt are loaded into it. train.py itself is left untouched, because
  runs in progress keep reading it, so the same rule is reimplemented here.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from pvil.data.dataset import HeldOutAccessError

OPEN_ENV, LIST_ENV = "PVIL_OPEN_TEST", "PVIL_TEST_LIST"


def read_list(path: str | Path) -> list[str]:
    """Entries of the fixed list, ignoring comment and blank lines and normalising runs of spaces.

    An entry is either a config path, which allows evaluation of the training view, or
    '<config path> <input view>', which allows evaluation of an S or N input instead. Paths are
    compared as the repository-relative strings they are written as."""
    out = []
    for line in Path(path).read_text().splitlines():
        c = " ".join(line.split("#", 1)[0].split())
        if c:
            out.append(c)
    return out


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_open_test(config_path: str, repo: Path, input_view: str | None = None) -> dict:
    """Authorise access to the held-out batch, raising HeldOutAccessError on failure and returning
    {list, sha256} for the record on success.

    When input_view is given, that is an input other than the training view, the list must hold a
    '<config> <input_view>' line. A line with the config alone authorises the training view only, and
    a line with a view authorises that input view only."""
    if os.environ.get(OPEN_ENV) != "1":
        raise HeldOutAccessError(f"the held-out batch is read only with {OPEN_ENV}=1, that is once the test is unsealed")
    lst = os.environ.get(LIST_ENV)
    if not lst or not Path(lst).is_file():
        raise HeldOutAccessError(f"{LIST_ENV} must point at the list file fixed before unsealing")
    rel = os.path.relpath(Path(config_path).resolve(), repo.resolve())
    key = rel if input_view is None else f"{rel} {input_view}"
    if key not in read_list(lst):
        raise HeldOutAccessError(f"'{key}' is not in the fixed list {lst}")
    return {"list": os.path.relpath(Path(lst).resolve(), repo.resolve()), "sha256": sha256(lst)}


CHECK_KEYS = ("dataset", "view", "seed", "preprocess_config", "model", "pvil", "data", "split_override")


def check_saved_config(cfg, saved, where: str) -> None:
    """Require the model and input keys to match the config stored at training time
    (results/.../config.yaml), and stop with SystemExit when the config file changed afterwards."""
    from omegaconf import OmegaConf
    for k in CHECK_KEYS:
        a_, b_ = (OmegaConf.to_container(c[k], resolve=True) if OmegaConf.is_config(c.get(k)) else c.get(k)
                  for c in (cfg, saved))
        if a_ != b_:
            raise SystemExit(f"{where}: '{k}' differs from the config used in training")


def assemble(dev_emb: np.ndarray, dev_idx: np.ndarray, ev_emb: np.ndarray, ev_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge the development and evaluation-batch embeddings in ascending crop order -> (emb, idx),
    stopping if any crop appears in both."""
    if len(dev_emb) != len(dev_idx) or len(ev_emb) != len(ev_idx):
        raise ValueError("the number of embedding rows differs from the number of crop indices")
    if dev_emb.shape[1] != ev_emb.shape[1]:
        raise ValueError(f"embedding width mismatch: {dev_emb.shape[1]} != {ev_emb.shape[1]}")
    if np.intersect1d(dev_idx, ev_idx).size:
        raise ValueError("the development and evaluation batches share crops")
    idx = np.concatenate([dev_idx, ev_idx])
    o = np.argsort(idx, kind="stable")
    return np.concatenate([dev_emb, ev_emb])[o], idx[o]


def build_inference_model(cfg, n_channels: int, channel_names: list):
    """Build the same encoder train.py builds; the trainable parameters are loaded by load_image_weights."""
    from omegaconf import OmegaConf
    from pvil.models.foundation import build_image_encoder
    from pvil.models.pvil import PVILEncoder, component_dims
    m, pv = cfg.model, cfg.get("pvil")
    if m.get("frozen", False):
        return build_image_encoder(cfg, n_channels, channel_names=channel_names, frozen=True)
    if pv is None:
        return build_image_encoder(cfg, n_channels, channel_names=channel_names)
    return PVILEncoder(n_channels, m.backbone, OmegaConf.to_container(m.lora), component_dims(pv))


def load_image_weights(model, state: dict) -> None:
    """Load the model.* trainable parameters of best.pt; any key that is absent has to be a frozen
    parameter or a buffer."""
    part = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    if not part:
        raise ValueError("the checkpoint holds no model.* parameters")
    missing, unexpected = model.load_state_dict(part, strict=False)
    if unexpected:
        raise ValueError(f"the checkpoint holds keys the model does not have: {unexpected[:5]}")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    lost = sorted(set(missing) & trainable)
    if lost:
        raise ValueError(f"trainable parameters are missing from the checkpoint: {lost[:5]}")
