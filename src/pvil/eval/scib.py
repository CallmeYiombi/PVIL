"""scIB metrics: the individual metrics come from the scib-metrics 0.5.10 Benchmarker and are
aggregated here.

Batch is the unweighted mean of iLISI, kBET, BRAS, graph connectivity and PCR comparison, with PCR
set to 0 before Harmony.
Bio is the mean of cLISI, KMeans NMI, KMeans ARI, silhouette label and isolated labels; the Leiden
NMI and ARI are switched off.
Total = 0.4 Batch + 0.6 Bio. Control wells are included here, which is specific to scIB.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pandas as pd

BATCH_KEYS = ("ilisi_knn", "kbet_per_label", "bras", "graph_connectivity", "pcr_comparison")
BIO_KEYS = ("clisi_knn", "nmi_ari_cluster_labels_kmeans_nmi", "nmi_ari_cluster_labels_kmeans_ari",
            "silhouette_label", "isolated_labels")


def kmeans_cpu_peak_gb(n_wells: int, n_labels: int, dim: int) -> float:
    """Estimate the peak memory in GB of scib-metrics KMeans on CPU. Each iteration materialises a
    (well, label, dimension) float32 array in full, and two of them overlap.
    Measured on synthetic data of 80,879 x 735 x 128: peak RSS 60.3 GB against 60.9 GB from this formula."""
    return 2 * n_wells * n_labels * dim * 4 / 1e9


def cpu_memory_block(n_wells: int, n_labels: int, dim: int, max_gb: float) -> str | None:
    """Return the reason when JAX runs on CPU and the expected KMeans memory exceeds max_gb, else None;
    this protects the memory of a shared machine."""
    if os.environ.get("JAX_PLATFORMS", "cpu").split(",")[0] != "cpu":
        return None
    need = kmeans_cpu_peak_gb(n_wells, n_labels, dim)
    if need <= max_gb:
        return None
    return (f"expected peak CPU KMeans memory {need:.0f} GB exceeds the limit of {max_gb:.0f} GB "
            f"({n_wells} wells x {n_labels} labels x {dim} dimensions)")


def aggregate(raw: dict[str, float], *, pre_harmony: bool, weights: dict, pcr_pre: float) -> dict:
    m = {k: float(raw[k]) for k in BATCH_KEYS + BIO_KEYS}
    if pre_harmony:
        m["pcr_comparison"] = pcr_pre
    batch = float(np.mean([m[k] for k in BATCH_KEYS]))
    bio = float(np.mean([m[k] for k in BIO_KEYS]))
    return {"metrics": m, "batch": batch, "bio": bio,
            "batch_without_pcr": float(np.mean([m[k] for k in BATCH_KEYS if k != "pcr_comparison"])),
            "total": weights["batch"] * batch + weights["bio"] * bio}


def scib_scores(x_pre: np.ndarray, x_post: np.ndarray, meta: pd.DataFrame, *, batch_col: str, label_col: str,
                weights: dict, pcr_pre: float, n_jobs: int = 16) -> dict:
    """Returns {"pre_harmony": {...}, "post_harmony": {...}}; meta is the well table in the order of x,
    control wells included."""
    import anndata as ad
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    a = ad.AnnData(np.zeros((len(meta), 1), np.float32),
                   obs=pd.DataFrame({"batch": meta[batch_col].astype(str).to_numpy(),
                                     "label": meta[label_col].astype(str).to_numpy()}))
    a.obsm["X_pca"] = np.asarray(x_pre, np.float32)
    a.obsm["X_pca_harmony"] = np.asarray(x_post, np.float32)
    bm = Benchmarker(a, batch_key="batch", label_key="label", embedding_obsm_keys=["X_pca", "X_pca_harmony"],
                     bio_conservation_metrics=BioConservation(nmi_ari_cluster_labels_leiden=False),
                     batch_correction_metrics=BatchCorrection(), pre_integrated_embedding_obsm_key="X_pca",
                     n_jobs=n_jobs, progress_bar=False)
    bm.benchmark()
    res = bm.get_results(clean_names=False)
    out = {}
    for stage, key in (("pre_harmony", "X_pca"), ("post_harmony", "X_pca_harmony")):
        out[stage] = aggregate(res.loc[key].to_dict(), pre_harmony=stage == "pre_harmony", weights=weights,
                               pcr_pre=pcr_pre)
    return out
