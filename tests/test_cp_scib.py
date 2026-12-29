import numpy as np
import pandas as pd

from pvil.eval.cp_features import (OBJECTS, compartment_masks, feature_columns, featurize_crop, filter_features,
                                   make_config, well_features)
from pvil.eval.cp_predict import cp_prediction, split_masks
from pvil.eval.scib import BATCH_KEYS, BIO_KEYS, aggregate, cpu_memory_block, kmeans_cpu_peak_gb, scib_scores


def _crop(n_ch=3, dtype=np.uint8):
    yy, xx = np.mgrid[:150, :150]
    r = np.hypot(yy - 75, xx - 75)
    cell = np.zeros((150, 150), np.uint16)
    cell[(np.hypot(yy - 75, xx - 20) < 15)] = 1
    cell[r < 30] = 2
    nuc = np.zeros_like(cell)
    nuc[r < 12] = 2
    img = np.random.default_rng(0).integers(0, np.iinfo(dtype).max, (n_ch, 150, 150)).astype(dtype)
    return img, nuc, cell


def test_compartments_disjoint_and_center_only():
    _, nuc, cell = _crop()
    m = compartment_masks(nuc, cell, 2)
    assert not (m[0] & m[1]).any()
    assert m[0].sum() > 0 and m[1].sum() > 0
    assert not m[:, cell == 1].any()


def test_featurize_crop_fixed_columns_uint8_and_uint16():
    for dtype in (np.uint8, np.uint16):
        img, nuc, cell = _crop(dtype=dtype)
        cfg = make_config(3)
        cols = feature_columns(cfg, 3)
        f = featurize_crop(img, nuc, cell, 2, cfg, len(cols) // len(OBJECTS))
        assert f.shape == (len(cols),) and np.isfinite(f).mean() > 0.9
        assert not any("Costes" in c for c in cols)


def test_featurize_empty_nucleus_is_nan_block():
    img, nuc, cell = _crop()
    cfg = make_config(3)
    n = len(feature_columns(cfg, 3)) // len(OBJECTS)
    f = featurize_crop(img, np.zeros_like(nuc), cell, 2, cfg, n).reshape(len(OBJECTS), n)
    assert np.isnan(f[0]).all() and np.isfinite(f[1]).any()


def test_well_features_nan_ignored_mean():
    cells = pd.DataFrame({"well_key": ["a", "a", "b"]})
    feats = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, np.nan]], np.float32)
    xw, meta = well_features(feats, cells)
    assert np.allclose(xw[0], [2.0, 4.0]) and np.isnan(xw[1]).all()
    assert meta.n_cells.tolist() == [2, 1] and meta.n_cells_failed.tolist() == [0, 1]


def test_filter_features_reasons():
    rng = np.random.default_rng(0)
    xw = rng.normal(size=(10, 4))
    xw[:6, 1] = np.nan
    ctrl = np.zeros(10, bool)
    ctrl[:4] = True
    xw[ctrl, 2] = 5.0
    keep, info = filter_features(xw, ctrl, 0.5)
    assert keep.tolist() == [True, False, False, True]
    assert info == {"n_input": 4, "drop_nan_frac": 1, "drop_control_zero_var": 1, "n_kept": 2}


def _meta(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"role": np.where(rng.random(n) < 0.1, "control", "perturbation"),
                         "is_heldout_batch": rng.random(n) < 0.3})


def test_split_masks_exclude_controls_and_eval_batch():
    meta = _meta()
    tr, te = split_masks(meta)
    ctrl = (meta.role == "control").to_numpy()
    ho = meta.is_heldout_batch.to_numpy()
    assert not (tr & (ctrl | ho)).any() and not (te & (ctrl | ~ho)).any()
    assert tr.sum() > 0 and te.sum() > 0


def test_cp_prediction_linear_target_r_near_one():
    rng = np.random.default_rng(0)
    meta = _meta()
    x = rng.normal(size=(len(meta), 50))
    y = x @ rng.normal(size=(50, 30)) + 0.01 * rng.normal(size=(len(meta), 30))
    y[:, 5] = 1.0
    tr, te = split_masks(meta)
    s, r, use = cp_prediction(x, y, tr, te, ridge_alpha=1.0, min_train_var=1e-8)
    assert s["median_r"] > 0.99 and s["n_features"] == 29 and not use[5]


def test_cp_prediction_scaler_fit_on_train_only():
    rng = np.random.default_rng(1)
    meta = _meta()
    x = rng.normal(size=(len(meta), 10))
    y = x @ rng.normal(size=(10, 5))
    tr, te = split_masks(meta)
    s1, r1, _ = cp_prediction(x, y, tr, te, ridge_alpha=1.0, min_train_var=1e-8)
    x2 = x.copy()
    x2[te] = x2[te] * 3 + 100
    y2 = y.copy()
    y2[te] = ((x2[te] - x[tr].mean(0)) / x[tr].std(0)) @ np.linalg.lstsq(
        (x[tr] - x[tr].mean(0)) / x[tr].std(0), y[tr] - y[tr].mean(0), rcond=None)[0] + y[tr].mean(0)
    s2, r2, _ = cp_prediction(x2, y2, tr, te, ridge_alpha=1e-8, min_train_var=1e-8)
    assert s2["median_r"] > 0.999


def test_scib_aggregate_formula_and_pre_pcr_zero():
    raw = {k: 0.5 for k in BATCH_KEYS + BIO_KEYS} | {"pcr_comparison": 0.9}
    a = aggregate(raw, pre_harmony=True, weights={"batch": 0.4, "bio": 0.6}, pcr_pre=0.0)
    assert a["metrics"]["pcr_comparison"] == 0.0
    assert np.isclose(a["batch"], 0.4) and np.isclose(a["batch_without_pcr"], 0.5)
    assert np.isclose(a["total"], 0.4 * a["batch"] + 0.6 * a["bio"])
    b = aggregate(raw, pre_harmony=False, weights={"batch": 0.4, "bio": 0.6}, pcr_pre=0.0)
    assert b["metrics"]["pcr_comparison"] == 0.9


def test_scib_scores_runs_on_small_data():
    rng = np.random.default_rng(0)
    n = 240
    meta = pd.DataFrame({"source": np.tile(["b1", "b2", "b3"], n // 3), "label": np.repeat([f"p{i}" for i in range(8)], n // 8)})
    lab = pd.factorize(meta.label)[0]
    x_pre = rng.normal(size=(n, 10)) + lab[:, None] + pd.factorize(meta.source)[0][:, None] * 2
    x_post = x_pre - pd.factorize(meta.source)[0][:, None] * 2
    out = scib_scores(x_pre, x_post, meta, batch_col="source", label_col="label", weights={"batch": 0.4, "bio": 0.6},
                      pcr_pre=0.0, n_jobs=1)
    pre, post = out["pre_harmony"], out["post_harmony"]
    assert set(pre["metrics"]) == set(BATCH_KEYS + BIO_KEYS) and pre["metrics"]["pcr_comparison"] == 0.0
    assert post["batch"] > pre["batch"]
    assert all(np.isfinite(v) for v in post["metrics"].values())


def test_kmeans_cpu_memory_guard(monkeypatch):
    n, k = 80879, 735
    assert abs(kmeans_cpu_peak_gb(n, k, 128) - 60.3) < 3
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert cpu_memory_block(n, k, 128, 250) is None
    assert cpu_memory_block(n, k, 384, 250) is None
    assert "GB" in cpu_memory_block(n, k, 1536, 250)
    assert kmeans_cpu_peak_gb(n, k, 1536) > 641
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    assert cpu_memory_block(n, k, 1536, 250) is None


def test_normalize_targets_plate_robust_z():
    from pvil.eval.cp_predict import normalize_targets

    rng = np.random.default_rng(2)
    plate = np.repeat(["p0", "p1", "p2"], 40)
    base = rng.normal(size=(120, 3))
    y = base * np.repeat([1.0, 3.0, 0.5], 40)[:, None] + np.repeat([0.0, 10.0, -5.0], 40)[:, None]
    y[:, 2] = 7.0
    ref = np.tile(np.arange(40) < 10, 3)
    z = normalize_targets(y, plate, ref)
    for p in ("p0", "p1", "p2"):
        r = z[(plate == p) & ref]
        assert np.allclose(np.median(r[:, :2], 0), 0, atol=1e-9)
        assert np.allclose(1.4826 * np.median(np.abs(r[:, :2]), 0), 1, atol=1e-9)
    assert np.isnan(z[:, 2]).all()
    zb = normalize_targets(base, plate, ref)
    assert np.allclose(z[:, :2], zb[:, :2])
