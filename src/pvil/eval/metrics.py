"""The evaluation metrics: cross-batch recall and replicate mAP.

The inputs are the well-level representation x [W, d] and the well table (label, role, plate_key,
source, is_heldout_batch).
Control wells are excluded from recall and enter mAP only as negatives, as treated-control pairs
within the same batch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pvil.data.dataset import HeldOutAccessError


def _guard(meta: pd.DataFrame, allow_test: bool) -> None:
    if meta.is_heldout_batch.any() and not allow_test:
        raise HeldOutAccessError("wells of the held-out batch are present; call with allow_test=True only for the final evaluation")


def cross_batch_recall(x: np.ndarray, meta: pd.DataFrame, ks=range(1, 11), *, allow_test: bool = False,
                       metric: str = "cosine") -> tuple[dict, pd.DataFrame]:
    """Queries are the non-control wells of the held-out batch and the gallery is the non-control wells
    of the other batches, compared by cosine and macro-averaged per perturbation.

    metric = "euclidean" is only for the low-dimensional non-image baselines; the fixed definition
    of the metric is cosine.
    """
    _guard(meta, allow_test)
    ks = list(ks)
    treat = (meta.role != "control").to_numpy()
    q = treat & meta.is_heldout_batch.to_numpy()
    g = treat & ~meta.is_heldout_batch.to_numpy()
    if metric == "cosine":
        xn = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
        sim = xn[q] @ xn[g].T
    elif metric == "euclidean":
        xq, xg = np.asarray(x[q], np.float64), np.asarray(x[g], np.float64)
        sim = -((xq ** 2).sum(1)[:, None] - 2 * xq @ xg.T + (xg ** 2).sum(1)[None, :])
    else:
        raise ValueError(metric)
    qlab = meta.label.to_numpy()[q]
    glab = meta.label.to_numpy()[g]
    top = np.argsort(-sim, axis=1)[:, :max(ks)]
    match = glab[top] == qlab[:, None]
    first = np.where(match.any(1), match.argmax(1) + 1, np.inf)
    per_well = pd.DataFrame({"label": qlab, **{f"R@{k}": (first <= k).astype(float) for k in ks}})
    per_pert = per_well.groupby("label").mean()
    per_pert["n_query_wells"] = per_well.groupby("label").size()
    res = {f"R@{k}": float(per_pert[f"R@{k}"].mean()) for k in ks}
    res |= {"n_query_wells": int(q.sum()), "n_gallery_wells": int(g.sum()), "n_query_perts": int(len(per_pert)),
            "n_gallery_perts": int(len(set(glab))),
            "query_perts_missing_in_gallery": int(len(set(qlab) - set(glab)))}
    return res, per_pert.reset_index()


def replicate_map(x: np.ndarray, meta: pd.DataFrame, *, null_size: int, alpha: float, seed: int = 0,
                  allow_test: bool = False, group_col: str = "source") -> tuple[dict, pd.DataFrame]:
    """copairs: a positive is the same perturbation in another batch, a negative a treated-control pair
    within the same batch.
    Treated-treated pairs within a batch are excluded through neg_diffby=is_control. The average
    precision of each treated well is averaged per perturbation and then macro-averaged.
    The p values come from the copairs permutation null (null_size) with Benjamini-Hochberg
    correction. The batch is the Harmony batch key (source).
    group_col="plate_key" selects the earlier definition, the physical plate, which is no longer used."""
    from copairs.map import average_precision, mean_average_precision

    _guard(meta, allow_test)
    m = pd.DataFrame({"label": meta.label.to_numpy(), "plate": meta[group_col].astype(str).to_numpy(),
                      "is_control": (meta.role == "control").to_numpy()})
    feats = np.asarray(x, dtype=np.float64)
    ap = average_precision(m, feats, pos_sameby=["label"], pos_diffby=["plate"],
                           neg_sameby=["plate"], neg_diffby=["is_control"], progress_bar=False)
    ap = ap[~ap.is_control]
    mp = mean_average_precision(ap, ["label"], null_size=null_size, threshold=alpha, seed=seed, progress_bar=False)
    res = {"mAP": float(mp.mean_average_precision.mean()),
           "frac_significant": float(mp.below_corrected_p.mean()) if "below_corrected_p" in mp else None,
           "n_perts": int(len(mp)), "n_ap_wells": int(ap.average_precision.notna().sum()), "group_col": group_col}
    return res, mp
