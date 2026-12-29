"""Reading the crop store and sampling the training minibatches.

CropStore reads the memmaps written by scripts/cache_crops.py (uint8 images and the binary nucleus
and cell masks of the centre cell) together with the crop table (cells.parquet). The masks_all.u1
bitfield needed by the N view, the union of every cell in the crop, comes from
`cache_crops.py --masks-all-only`. The held-out batch cannot be read without allow_test=True.
The CD/SD patch intensity (`density`) is the number of cells in the field of view, min-max scaled
to the integers [0, 255] and divided by 255.
The minimum and maximum are taken over the training-batch cells alone, so the held-out batch does
not enter even a preprocessing constant.

BalancedBatchSampler draws n_perts perturbations with k cells each, plus k control cells, per step.
Within a perturbation it cycles through the batches (sources) in random order, which secures
cross-batch coverage.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CONTROL_LABEL = "__control__"
MASK_ALL_NUC, MASK_ALL_CELL = 1, 2


class HeldOutAccessError(RuntimeError):
    pass


class CropStore:
    def __init__(self, cache_dir: str | Path, val_batch: str | None = None,
                 heldout_batch: str | None = None, exclude_sources=()):
        """val_batch is the P-strict validation batch (configs/splits/<dataset>.yaml); None selects
        P-orig, which has no validation split.

        heldout_batch and exclude_sources override the split for a LOBO fold. With heldout_batch set,
        that batch becomes the evaluation batch in place of the is_heldout_batch column baked into
        the crop table, and the batches of exclude_sources are removed from every split. The label
        space (self.perts) stays that of the whole table regardless of the exclusions, so that the
        head keeps the same size across folds and the folds remain comparable."""
        self.dir = Path(cache_dir)
        meta = json.loads((self.dir / "meta.json").read_text())
        n = meta["n"]
        self.meta = meta
        self._mm: dict = {}
        cells = pd.read_parquet(cache_dir / "cells.parquet")
        assert len(cells) == n and (cells.crop_index.to_numpy() == np.arange(n)).all()
        cells["label"] = cells.label.where(cells.role != "control", CONTROL_LABEL)
        self.perts = sorted(cells.loc[cells.role == "perturbation", "label"].unique())
        lut = {p: i for i, p in enumerate(self.perts)} | {CONTROL_LABEL: len(self.perts)}
        cells["label_idx"] = cells.label.map(lut).astype(np.int64)
        src = cells.source.astype(str)
        if heldout_batch is not None:
            cells["is_heldout_batch"] = (src == str(heldout_batch)).to_numpy()
            if not cells.is_heldout_batch.any():
                raise ValueError(f"heldout_batch {heldout_batch} is not in the crop table")
        cells["is_excluded"] = src.isin([str(s) for s in exclude_sources]).to_numpy()
        if (cells.is_excluded & cells.is_heldout_batch).any():
            raise ValueError("exclude_sources overlaps the held-out batch")
        cells["is_val_batch"] = (src == str(val_batch)).to_numpy() if val_batch is not None else False
        if val_batch is not None and not cells.is_val_batch.any():
            raise ValueError(f"val_batch {val_batch} is not in the crop table")
        if (cells.is_val_batch & cells.is_heldout_batch).any():
            raise ValueError("val_batch overlaps the held-out batch")
        if (cells.is_val_batch & cells.is_excluded).any():
            raise ValueError("val_batch overlaps exclude_sources")
        self.val_batch, self.heldout_batch = val_batch, heldout_batch
        self.exclude_sources = tuple(str(s) for s in exclude_sources)
        self.cells = cells
        n_cells = cells.fov_n_cells.to_numpy(np.float64)
        tr = n_cells[~cells.is_heldout_batch.to_numpy() & ~cells.is_val_batch.to_numpy()
                     & ~cells.is_excluded.to_numpy()]
        self.density_range = (float(tr.min()), float(tr.max()))
        lo, hi = self.density_range
        self.density = (np.round(np.clip((n_cells - lo) / max(hi - lo, 1.0), 0, 1) * 255) / 255).astype(np.float32)

    def __getstate__(self):
        return {**self.__dict__, "_mm": {}}

    def _memmap(self, name: str, n_ch: int) -> np.memmap:
        if name not in self._mm:
            s = self.meta["crop_size"]
            self._mm[name] = np.memmap(self.dir / name, dtype=np.uint8, mode="r", shape=(self.meta["n"], n_ch, s, s))
        return self._mm[name]

    @property
    def images(self) -> np.memmap:
        return self._memmap("images.u8", self.meta["n_channels"])

    @property
    def masks(self) -> np.memmap:
        return self._memmap("masks.u1", 2)

    @property
    def masks_all(self) -> np.memmap:
        if not (self.dir / "masks_all.u1").exists():
            raise FileNotFoundError(f"{self.dir}/masks_all.u1 is missing; build it with scripts/cache_crops.py --masks-all-only")
        return self._memmap("masks_all.u1", 1)

    @property
    def n_perts(self) -> int:
        return len(self.perts)

    def indices(self, split: str, allow_test: bool = False) -> np.ndarray:
        """split: train (without the held-out and validation batches) | val (the P-strict validation
        batch) | dev (everything but the held-out batch, that is train and val together)
        | heldout | all."""
        h = self.cells.is_heldout_batch.to_numpy()
        v = self.cells.is_val_batch.to_numpy()
        k = ~self.cells.is_excluded.to_numpy()
        if split in ("heldout", "all") and not allow_test:
            raise HeldOutAccessError(f"split={split} includes the held-out batch; allow_test=True is required")
        if split == "val" and self.val_batch is None:
            raise ValueError("the val split exists only under P-strict, with val_batch set")
        return {"train": np.flatnonzero(~h & ~v & k), "val": np.flatnonzero(v & k), "dev": np.flatnonzero(~h & k),
                "heldout": np.flatnonzero(h & k), "all": np.flatnonzero(k)}[split]

    def load(self, idx, with_all: bool = False) -> tuple[torch.Tensor, ...]:
        """Read in sorted order and return in the original order -> (img uint8, nuc bool, cell bool,
        label_idx).
        With with_all set, (all nuclei bool, all cells bool) is appended, as the N view needs."""
        idx = np.asarray(idx)
        o = np.argsort(idx)
        inv = np.empty_like(o)
        inv[o] = np.arange(len(o))
        s = idx[o]
        img = self.images[s][inv]
        m = self.masks[s][inv]
        lab = self.cells.label_idx.to_numpy()[idx]
        out = (torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(m[:, 0] > 0),
               torch.from_numpy(m[:, 1] > 0), torch.from_numpy(lab))
        if not with_all:
            return out
        a = self.masks_all[s][inv][:, 0]
        return out + (torch.from_numpy((a & MASK_ALL_NUC) > 0), torch.from_numpy((a & MASK_ALL_CELL) > 0))


class BalancedBatchSampler:
    """An iterator over arrays of indices; one epoch is steps_per_epoch steps."""

    def __init__(self, cells: pd.DataFrame, pool: np.ndarray, n_perts: int, k: int, n_control: int,
                 steps_per_epoch: int, seed: int):
        sub = pd.DataFrame({"pos": pool, "label_idx": cells.label_idx.to_numpy()[pool],
                            "source": cells.source.to_numpy()[pool], "label": cells.label.to_numpy()[pool]})
        self.groups: dict[int, list[np.ndarray]] = {}
        for (lab, _src), g in sub.groupby(["label_idx", "source"], sort=True):
            self.groups.setdefault(int(lab), []).append(g.pos.to_numpy())
        ctrl = sub.loc[sub.label == CONTROL_LABEL, "label_idx"]
        self.control = self.groups.pop(int(ctrl.iloc[0])) if len(ctrl) else None
        self.pert_ids = np.array(sorted(self.groups))
        if len(self.pert_ids) < n_perts:
            raise ValueError(f"{len(self.pert_ids)} perturbations is fewer than the {n_perts} per batch")
        self.n_perts, self.k, self.n_control = n_perts, k, n_control
        self.steps_per_epoch = steps_per_epoch
        self.rng = np.random.default_rng(seed)
        self._queue = np.array([], dtype=int)

    def _draw(self, per_source: list[np.ndarray], n: int) -> np.ndarray:
        order = self.rng.permutation(len(per_source))
        out = []
        for j in range(n):
            src = per_source[order[j % len(order)]]
            out.append(src[self.rng.integers(len(src))])
        return np.asarray(out)

    def _next_perts(self) -> np.ndarray:
        if len(self._queue) < self.n_perts:
            self._queue = np.concatenate([self._queue, self.rng.permutation(self.pert_ids)])
        out, self._queue = self._queue[:self.n_perts], self._queue[self.n_perts:]
        if len(np.unique(out)) < len(out):
            out = self.rng.choice(self.pert_ids, self.n_perts, replace=False)
        return out

    def __iter__(self):
        for _ in range(self.steps_per_epoch):
            idx = [self._draw(self.groups[p], self.k) for p in self._next_perts()]
            if self.control is not None and self.n_control:
                idx.append(self._draw(self.control, self.n_control))
            yield np.concatenate(idx)

    def __len__(self):
        return self.steps_per_epoch


def steps_per_epoch(n_train: int, batch_size: int) -> int:
    return math.ceil(n_train / batch_size)
