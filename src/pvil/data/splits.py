"""Selection of the P-strict validation batch.

Pre-registered rule: among the training batches (the held-out batch excluded), take the batch whose
number of wells (control wells included, wells that have crops) is the median. If the number of
training batches is even, take the smaller of the two middle batches. Ties are broken by batch name
in lexicographic order.
"""

from __future__ import annotations

import pandas as pd


def well_counts(cells: pd.DataFrame) -> pd.Series:
    tr = cells[~cells.is_heldout_batch.to_numpy()]
    return tr.drop_duplicates("well_key").groupby("source").size()


def select_val_batch(cells: pd.DataFrame) -> str:
    w = well_counts(cells)
    order = sorted(w.index, key=lambda s: (w[s], str(s)))
    n = len(order)
    if n < 3:
        raise ValueError(f"only {n} training batches: cannot set aside a validation batch")
    lo = order[(n - 1) // 2]
    target = w[lo]
    return sorted([s for s in order if w[s] == target], key=str)[0]


def sealed_batches(dataset: str, repo) -> list[str]:
    from omegaconf import OmegaConf
    base = OmegaConf.load(f"{repo}/configs/splits/{dataset}.yaml")
    return [str(b) for b in base.heldout_batch]


def run_split(cfg, repo) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Return (val_batch, heldout_batch, exclude_sources).

    A heldout_batch of None means the value baked into the crop table is used. Under P-orig
    (protocol != P-strict) val_batch is None. A split_override marks the run as a LOBO fold.
    """
    from omegaconf import OmegaConf
    strict = cfg.protocol == "P-strict"
    base = OmegaConf.load(f"{repo}/configs/splits/{cfg.dataset}.yaml")
    ov = cfg.get("split_override")
    if ov is None:
        return (str(base.val_batch) if strict else None), None, ()
    if not strict:
        raise ValueError("split_override is only used under P-strict")
    val, hd = str(ov.val_batch), str(ov.heldout_batch)
    ex = tuple(str(s) for s in ov.get("exclude_sources", []))
    if val == hd:
        raise ValueError(f"val_batch and heldout_batch are the same: {hd}")
    if hd in ex or val in ex:
        raise ValueError("the val and held-out batches cannot be listed in exclude_sources")
    missing = [b for b in sealed_batches(cfg.dataset, repo) if b != hd and b not in ex]
    if missing:
        raise ValueError(f"sealed batch {missing} must be listed in exclude_sources")
    return val, hd, ex


def apply_split(cells, heldout_batch: str | None):
    """Recompute is_heldout_batch in the crop table (cells.parquet) from an override.

    Rows are kept as they are. This is for evaluate.py, which reads the table directly instead of
    going through CropStore. Rows are not dropped because a crop index in an embedding file is a
    positional index into the whole table, so dropping rows here would misalign cells.iloc[idx].
    Excluded batches are already absent from the crop indices on the embedding side, and
    evaluate.py checks that separately.
    """
    if heldout_batch is None:
        return cells
    out = cells.assign(is_heldout_batch=(cells.source.astype(str) == str(heldout_batch)).to_numpy())
    if not out.is_heldout_batch.any():
        raise ValueError(f"heldout_batch {heldout_batch} is not in the crop table")
    return out
