"""Targets of the CP feature prediction task: cp_measure features of the cell at the centre of a crop.

These are evaluation targets only. They are never used as a training objective, as an auxiliary
loss or as a hyperparameter selection criterion.
Compartments: the nucleus (nuc == center_label) and the cytoplasm (pixels where
cell == center_label but the nucleus is not).
Intensities are the raw dtype values divided by the dtype maximum (uint8 /255 for RxRx,
uint16 /65535 for JUMP), with no view normalisation and no illumination correction.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

OBJECTS = ("nuclei", "cytoplasm")


def make_config(n_channels: int) -> dict:
    """Enable only the features of the specification; Costes measures are not part of it and stay off."""
    from cp_measure.featurizer import make_featurizer_config

    return make_featurizer_config([f"ch{i}" for i in range(n_channels)], objects=list(OBJECTS),
                                  correlation_costes=False)


def feature_columns(cfg: dict, n_channels: int) -> list[str]:
    """The column names depend only on the number of channels and the settings, so they are fixed once
    from a synthetic input."""
    from cp_measure.featurizer import featurize

    yy, xx = np.mgrid[:64, :64]
    r = np.hypot(yy - 32, xx - 32)
    masks = np.stack([r < 8, (r < 20) & (r >= 8)]).astype(np.int32)
    img = np.random.default_rng(0).random((n_channels, 64, 64)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, cols, _ = featurize(img, masks, cfg)
    return [f"{o}__{c}" for o in OBJECTS for c in cols]


def compartment_masks(nuc: np.ndarray, cell: np.ndarray, center_label: int) -> np.ndarray:
    n = nuc == center_label
    c = (cell == center_label) & ~n
    return np.stack([n, c]).astype(np.int32)


def featurize_crop(img: np.ndarray, nuc: np.ndarray, cell: np.ndarray, center_label: int, cfg: dict,
                   n_cols_per_object: int) -> np.ndarray:
    """One centre cell -> [len(OBJECTS) * n_cols_per_object] float32; an empty compartment gives NaN."""
    from cp_measure.featurizer import featurize

    out = np.full((len(OBJECTS), n_cols_per_object), np.nan, np.float32)
    masks = compartment_masks(nuc, cell, center_label)
    if not masks.any():
        return out.ravel()
    x = img.astype(np.float32) / np.iinfo(img.dtype).max
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d, _, rows = featurize(x, masks, cfg)
    for row, (_, obj, _) in zip(d, rows):
        out[OBJECTS.index(obj)] = row
    return out.ravel()


class WellAccumulator:
    """Accumulate the well means of the cell features (ignoring NaN) shard by shard, so the full
    cell-by-feature matrix never has to be held in memory."""

    def __init__(self, cells: pd.DataFrame, n_features: int):
        self.codes, self.wells = pd.factorize(cells.well_key, sort=True)
        self.sums = np.zeros((len(self.wells), n_features))
        self.cnt = np.zeros((len(self.wells), n_features), np.int64)
        self.failed = np.zeros(len(self.wells), np.int64)

    def add(self, start: int, feats: np.ndarray) -> None:
        codes = self.codes[start:start + len(feats)]
        ok = np.isfinite(feats)
        np.add.at(self.sums, codes, np.where(ok, feats, 0.0))
        np.add.at(self.cnt, codes, ok)
        np.add.at(self.failed, codes, ~ok.any(axis=1))

    def result(self) -> tuple[np.ndarray, pd.DataFrame]:
        with np.errstate(invalid="ignore", divide="ignore"):
            xw = np.where(self.cnt > 0, self.sums / np.maximum(self.cnt, 1), np.nan)
        meta = pd.DataFrame({"well_key": self.wells, "n_cells": np.bincount(self.codes, minlength=len(self.wells)),
                             "n_cells_failed": self.failed})
        return xw.astype(np.float32), meta


def well_features(feats: np.ndarray, cells: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Well means of the cell features, ignoring NaN; meta records the number of cells per well and how
    many of them failed to be measured."""
    acc = WellAccumulator(cells, feats.shape[1])
    acc.add(0, feats)
    return acc.result()


def filter_features(xw: np.ndarray, is_control: np.ndarray, max_nan_frac: float) -> tuple[np.ndarray, dict]:
    """Drop features whose NaN fraction over wells exceeds max_nan_frac and features with zero variance
    over the control wells. Returns (keep mask, counts per reason)."""
    nan_frac = np.isnan(xw).mean(axis=0)
    drop_nan = nan_frac > max_nan_frac
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ctrl_var = np.nanvar(xw[is_control], axis=0)
    drop_var = ~drop_nan & ~(ctrl_var > 0)
    keep = ~drop_nan & ~drop_var
    return keep, {"n_input": int(xw.shape[1]), "drop_nan_frac": int(drop_nan.sum()),
                  "drop_control_zero_var": int(drop_var.sum()), "n_kept": int(keep.sum())}
