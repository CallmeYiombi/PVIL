"""CP feature prediction: well embeddings -> cp_measure well features with a multi-output ridge,
scored by the median Pearson r.

The ridge is fitted on the non-control wells of the training batches and scored on the non-control
wells of the evaluation batch (the held-out batch, or the validation batch with --split val).
Embedding standardisation is fitted on the training set alone, and features whose training-set
variance is below min_train_var are dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def split_masks(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """meta.is_heldout_batch marks the evaluation batch, as in evaluate.py; control wells are excluded
    from both sides."""
    pert = (meta.role != "control").to_numpy()
    ev = meta.is_heldout_batch.to_numpy().astype(bool)
    return pert & ~ev, pert & ev


def normalize_targets(y: np.ndarray, group: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-group (plate) robust z: (y - median of the reference wells) / (1.4826 * MAD of the reference wells).

    ref is the mask of the reference wells (the controls, or all of them). When the MAD of the
    reference wells of a group is zero or NaN, the values of that group become NaN and
    cp_prediction fills them with the training-set mean. This is an unsupervised transform of the
    target and is identical for every method.
    """
    import warnings

    y = np.asarray(y, np.float64)
    out = np.full_like(y, np.nan)
    for g in np.unique(group):
        m = group == g
        r = y[m & ref]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(r, axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(r - med), axis=0)
        ok = np.isfinite(mad) & (mad > 0)
        out[np.ix_(m, ok)] = (y[m][:, ok] - med[ok]) / mad[ok]
    return out


def cp_prediction(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, *, ridge_alpha: float,
                  min_train_var: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Returns (summary, r per feature for the features used, mask of the features used over the columns of y).

    NaN in y, which marks a feature with no usable cell in that well, is filled with the training-set
    mean, and so is NaN in the evaluation wells.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    assert not (train & test).any()
    y = np.asarray(y, np.float64)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(y[train], axis=0)
        var = np.nanvar(y[train], axis=0)
    use = np.isfinite(var) & (var >= min_train_var)
    y = np.where(np.isnan(y), mu, y)[:, use]
    sc = StandardScaler().fit(x[train])
    model = Ridge(alpha=ridge_alpha).fit(sc.transform(x[train]), y[train])
    pred = model.predict(sc.transform(x[test]))
    obs = y[test]
    pc, oc = pred - pred.mean(0), obs - obs.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (pc * oc).sum(0) / np.sqrt((pc ** 2).sum(0) * (oc ** 2).sum(0))
    summary = {"median_r": float(np.nanmedian(r)), "mean_r": float(np.nanmean(r)), "n_features": int(use.sum()),
               "n_features_r_nan": int(np.isnan(r).sum()), "n_train_wells": int(train.sum()),
               "n_eval_wells": int(test.sum()), "ridge_alpha": ridge_alpha}
    return summary, r, use
