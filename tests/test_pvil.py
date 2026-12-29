import json

import numpy as np
import pandas as pd
import pytest
import torch

from pvil.data.dataset import CONTROL_LABEL, CropStore, HeldOutAccessError
from pvil.data.splits import select_val_batch
from pvil.data.views import build_batch, build_pair
from pvil.losses.pvil import null_context, pvil3_loss, pvil_loss, view_consistency
from omegaconf import OmegaConf

from pvil.models.pvil import BatchDiscriminator, SplitHead, component_dims, grad_reverse, grl_coef

AUG = {"brightness": 0.1, "contrast": 0.1, "rotate_deg": [0, 90], "hflip": True, "vflip": True}


def test_grad_reverse_identity_forward_negated_backward():
    x = torch.randn(4, 3, requires_grad=True)
    y = grad_reverse(x, 0.5)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.5))


def test_grl_coef_ramp():
    assert grl_coef(0, 100, 2.0) == 0.0
    assert grl_coef(50, 100, 2.0) == pytest.approx(1.0)
    assert grl_coef(500, 100, 2.0) == 2.0


def test_null_and_view_losses():
    assert null_context(torch.zeros(5, 32)) == 0
    a = torch.randn(6, 8, requires_grad=True)
    b = torch.randn(6, 8, requires_grad=True)
    assert view_consistency(a, a.detach().clone()).item() == pytest.approx(0.0, abs=1e-6)
    view_consistency(a, b).backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    a.grad = None
    view_consistency(a, b.detach()).backward()
    assert a.grad.abs().sum() > 0


def test_build_pair_uses_same_augmentation_for_both_views():
    torch.manual_seed(0)
    img = torch.randint(0, 255, (3, 2, 16, 16), dtype=torch.uint8)
    nuc = torch.zeros(3, 16, 16, dtype=torch.bool)
    nuc[:, 6:10, 6:10] = True
    cell = torch.zeros(3, 16, 16, dtype=torch.bool)
    cell[:, 4:12, 4:12] = True
    kw = dict(dna_idx=0, size=16, augment=AUG)
    pair = build_pair(img, nuc, cell, views=("C", "S"), gen=torch.Generator().manual_seed(7), **kw)
    for v in ("C", "S"):
        ref = build_batch(img, nuc, cell, view=v, gen=torch.Generator().manual_seed(7), **kw)
        assert torch.allclose(pair[v], ref)


def test_split_head_alpha_and_dims():
    h = SplitHead(16, {"c": 6, "x": 2})
    x = torch.randn(4, 16)
    assert h(x).shape == (4, 8)
    h.alpha = 0.0
    assert torch.all(h(x)[:, 6:] == 0)
    zc, zx = h.components(x)
    assert zc.shape == (4, 6) and zx.shape == (4, 2)


def test_pvil_loss_terms_finite_and_disc_learns_direction():
    torch.manual_seed(0)
    b, nb = 16, 3
    zc_C, zx_C, zc_S, zx_S = (torch.randn(b, d, requires_grad=True) for d in (6, 2, 6, 2))
    z_pert = torch.randn(b, 8)
    labels = torch.arange(b) % 4
    bid = torch.arange(b) % nb
    dx, dc = BatchDiscriminator(2, 8, nb, 16), BatchDiscriminator(6, 8, nb, 16)
    w = {"beta": 0.5, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_x": 1.0, "lambda_c": 0.1}
    out = pvil_loss(zc_C, zx_C, zc_S, zx_S, z_pert, labels, bid, torch.tensor(0.1), dx, dc, 1.0, w)
    assert all(torch.isfinite(v) for v in out.values())
    out["inv_x"].backward(retain_graph=True)
    g_enc = zx_C.grad.clone()
    zx_C.grad = None
    out0 = pvil_loss(zc_C, zx_C, zc_S, zx_S, z_pert, labels, bid, torch.tensor(0.1), dx, dc, 0.0, w)
    out0["inv_x"].backward()
    assert g_enc.abs().sum() > 0 and zx_C.grad.abs().sum() == 0
    w0 = w | {"lambda_x": 0.0, "lambda_c": 0.0}
    out1 = pvil_loss(zc_C, zx_C, zc_S, zx_S, z_pert, labels, bid, torch.tensor(0.1), dx, dc, 1.0, w0)
    assert out1["inv_x"] == 0 and "disc_acc_x" not in out1


def test_select_val_batch_rules():
    def cells(counts):
        rows = [{"well_key": f"{s}_{i}", "source": s, "is_heldout_batch": False} for s, n in counts.items()
                for i in range(n)]
        return pd.DataFrame(rows + [{"well_key": "h", "source": "H", "is_heldout_batch": True}])
    assert select_val_batch(cells({"a": 1, "b": 5, "c": 3})) == "c"
    assert select_val_batch(cells({"a": 1, "b": 5, "c": 3, "d": 4})) == "c"
    assert select_val_batch(cells({"z": 2, "y": 2, "x": 2, "w": 9})) == "x"


def test_p_strict_split(tmp_path):
    rows = []
    for src in ("b1", "b2", "b3", "b4"):
        for lab in ["p0", "p1", CONTROL_LABEL]:
            rows.append({"label": lab, "source": src, "is_heldout_batch": src == "b4",
                         "role": "control" if lab == CONTROL_LABEL else "perturbation"})
    c = pd.DataFrame(rows).assign(crop_index=lambda d: np.arange(len(d)), well_key="w", plate_key="p",
                                  fov_n_cells=lambda d: np.arange(len(d)) + 10)
    c.to_parquet(tmp_path / "cells.parquet")
    (tmp_path / "meta.json").write_text(json.dumps({"n": len(c), "n_channels": 2, "crop_size": 8}))
    store = CropStore(tmp_path, val_batch="b2")
    tr, va, dev = store.indices("train"), store.indices("val"), store.indices("dev")
    assert set(tr).isdisjoint(va) and set(dev) == set(tr) | set(va)
    assert (c.source.iloc[va] == "b2").all() and not c.is_heldout_batch.iloc[dev].any()
    with pytest.raises(HeldOutAccessError):
        store.indices("heldout")
    trn = c.fov_n_cells[c.source.isin(["b1", "b3"])]
    assert store.density_range == (trn.min(), trn.max())
    with pytest.raises(ValueError):
        CropStore(tmp_path, val_batch="b4")
    with pytest.raises(ValueError):
        CropStore(tmp_path).indices("val")


def test_component_dims_v1_v2_and_head_retrieval():
    assert component_dims(OmegaConf.create({"dim_c": 96, "dim_x": 32})) == {"c": 96, "x": 32}
    d2 = component_dims(OmegaConf.create({"dim_c": 80, "dim_n": 48, "dim_b": 16}))
    assert list(d2) == ["c", "n", "b"]
    h = SplitHead(16, d2)
    x = torch.randn(4, 16)
    zc, zn, zb = h.components(x)
    out = h(x)
    assert out.shape == (4, 128)
    assert torch.allclose(out, torch.cat([zc, zn], -1))
    h.alpha = 0.0
    assert torch.all(h(x)[:, 80:] == 0)
    sd = SplitHead(16, {"c": 6, "x": 2}).state_dict()
    assert any(k.startswith("head_c.") for k in sd) and any(k.startswith("head_x.") for k in sd)


def _z3(b, dims, grad=True):
    return {v: {k: torch.randn(b, d, requires_grad=grad) for k, d in dims.items()} for v in ("C", "N", "S")}


@pytest.mark.parametrize("mode", ["abs", "share"])
def test_pvil3_loss_terms_and_gradients(mode):
    torch.manual_seed(0)
    b, nb, dims = 16, 3, {"c": 6, "n": 4, "b": 2}
    z = _z3(b, dims)
    z_pert = torch.randn(b, 10)
    labels, bid = torch.arange(b) % 4, torch.arange(b) % nb
    discs = {"b": BatchDiscriminator(2, 10, nb, 16), "c": BatchDiscriminator(6, 10, nb, 16)}
    w = {"beta": 0.5, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_b": 1.0, "lambda_c": 0.1, "lambda_n": 0.0}
    out = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, w, null_mode=mode)
    assert all(torch.isfinite(v) for v in out.values())
    assert out["inv_n"] == 0 and "disc_acc_n" not in out
    out["task_C"].backward(retain_graph=True)
    assert z["C"]["b"].grad is None or z["C"]["b"].grad.abs().sum() == 0
    assert z["C"]["n"].grad.abs().sum() > 0
    for t in z.values():
        for x in t.values():
            x.grad = None
    out["null"].backward(retain_graph=True)
    assert z["S"]["n"].grad.abs().sum() > 0 and z["N"]["b"].grad.abs().sum() > 0 and z["S"]["b"].grad.abs().sum() > 0
    assert z["C"]["n"].grad is None and z["C"]["b"].grad is None and z["N"]["n"].grad is None
    if mode == "share":
        assert z["S"]["c"].grad is None
    for t in z.values():
        for x in t.values():
            x.grad = None
    out["view"].backward(retain_graph=True)
    assert z["S"]["n"].grad is None and z["C"]["b"].grad is None
    assert all(z[v]["c"].grad.abs().sum() > 0 for v in ("C", "N", "S"))


def test_pvil3_null_share_is_scale_invariant_and_zero_when_empty():
    dims = {"c": 6, "n": 4, "b": 2}
    z = _z3(8, dims, grad=False)
    for k in ("n", "b"):
        z["S"][k] = torch.zeros(8, dims[k])
    z["N"]["b"] = torch.zeros(8, 2)
    w = {"beta": 0.0, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_b": 0.0, "lambda_c": 0.0, "lambda_n": 0.0}
    args = (torch.randn(8, 10), torch.arange(8) % 2, torch.arange(8) % 2, torch.tensor(0.1), {}, 1.0, w)
    assert pvil3_loss(z, *args, null_mode="share")["null"] == 0
    z["S"]["n"] = torch.randn(8, 4)
    a = pvil3_loss(z, *args, null_mode="share")["null_nS"]
    zz = {v: {k: 10 * x for k, x in t.items()} for v, t in z.items()}
    assert pvil3_loss(zz, *args, null_mode="share")["null_nS"] == pytest.approx(a.item(), rel=1e-5)
    assert 0 < a < 1


def test_build_pair_cns_with_all_masks():
    img = torch.randint(0, 255, (2, 2, 16, 16), dtype=torch.uint8)
    nuc = torch.zeros(2, 16, 16, dtype=torch.bool)
    nuc[:, 6:10, 6:10] = True
    cell = torch.zeros(2, 16, 16, dtype=torch.bool)
    cell[:, 4:12, 4:12] = True
    cell_all = cell.clone()
    cell_all[:, 0:3, 0:3] = True
    xs = build_pair(img, nuc, cell, views=("C", "N", "S"), dna_idx=0, size=16, augment=None,
                    masks_all=(nuc.clone(), cell_all))
    assert set(xs) == {"C", "N", "S"} and all(x.shape == xs["C"].shape for x in xs.values())
    assert not torch.equal(xs["N"], xs["S"]) and not torch.equal(xs["C"], xs["N"])


def test_disc_input_norm_scale_invariant_and_default_unchanged():
    torch.manual_seed(0)
    z, cond = torch.randn(6, 5), torch.randn(6, 4)
    d = BatchDiscriminator(5, 4, 3, 16, normalize_input=True)
    assert torch.allclose(d(z, cond, 1.0), d(100.0 * z, cond, 1.0), atol=1e-5)
    d0 = BatchDiscriminator(5, 4, 3, 16)
    assert not d0.normalize_input
    ref = d0.net(torch.cat([z, torch.nn.functional.normalize(cond, dim=-1)], -1))
    assert torch.allclose(d0(z, cond, 1.0), ref)


def test_disc_input_norm_grad_reversed_and_bounded():
    torch.manual_seed(1)
    z = torch.randn(4, 5, requires_grad=True)
    d = BatchDiscriminator(5, 0, 3, 16, normalize_input=True)
    y = torch.tensor([0, 1, 2, 0])
    torch.nn.functional.cross_entropy(d(z, None, 1.0), y).backward()
    g_rev = z.grad.clone()
    z.grad = None
    torch.nn.functional.cross_entropy(d(z, None, 0.0) * 0 + d.net(torch.nn.functional.normalize(z, dim=-1)), y).backward()
    assert torch.allclose(g_rev, -z.grad, atol=1e-6)
    assert torch.allclose((g_rev * z).sum(-1), torch.zeros(4), atol=1e-5)


def test_pvil3_task_n_off_by_default_and_trains_only_zn():
    torch.manual_seed(0)
    b, nb, dims = 16, 3, {"c": 6, "n": 4, "b": 2}
    z_pert = torch.randn(b, 10)
    labels, bid = torch.arange(b) % 4, torch.arange(b) % nb
    discs = {"b": BatchDiscriminator(2, 10, nb, 16), "c": BatchDiscriminator(6, 10, nb, 16)}
    w = {"beta": 0.5, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_b": 1.0, "lambda_c": 0.1, "lambda_n": 0.0}
    z = _z3(b, dims)
    torch.manual_seed(1)
    base = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, w)
    assert base["task_n"] == 0
    torch.manual_seed(1)
    on = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, {**w, "lambda_task_n": 0.5})
    assert torch.isfinite(on["task_n"]) and on["task_n"] > 0
    assert torch.allclose(on["total"], base["total"] + 0.5 * on["task_n"], atol=1e-5)
    on["task_n"].backward()
    assert z["C"]["n"].grad.abs().sum() > 0
    assert z["C"]["c"].grad is None and z["N"]["n"].grad is None and z["C"]["b"].grad is None


@pytest.mark.parametrize("cond_dim", [10, 0])
def test_pvil3_lambda_cat_adversary_on_retrieval_embedding(cond_dim):
    torch.manual_seed(0)
    b, nb, dims = 16, 3, {"c": 6, "n": 4, "b": 2}
    z_pert = torch.randn(b, 10)
    labels, bid = torch.arange(b) % 4, torch.arange(b) % nb
    discs = {"b": BatchDiscriminator(2, 10, nb, 16), "c": BatchDiscriminator(6, 10, nb, 16),
             "cat": BatchDiscriminator(10, cond_dim, nb, 16)}
    w = {"beta": 0.5, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_b": 1.0, "lambda_c": 0.1, "lambda_n": 0.0}
    z = _z3(b, dims)
    base = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, w)
    assert base["inv_cat"] == 0 and "disc_acc_cat" not in base
    on = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, {**w, "lambda_cat": 3.0})
    assert torch.allclose(on["total"], base["total"] + 3.0 * on["inv_cat"], atol=1e-5)
    on["inv_cat"].backward()
    assert z["C"]["c"].grad.abs().sum() > 0 and z["C"]["n"].grad.abs().sum() > 0
    assert z["C"]["b"].grad is None and z["S"]["c"].grad is None


def test_pvil3_view_pairs_c_option_excludes_s():
    torch.manual_seed(0)
    b, nb, dims = 16, 3, {"c": 6, "n": 4, "b": 2}
    z_pert = torch.randn(b, 10)
    labels, bid = torch.arange(b) % 4, torch.arange(b) % nb
    discs = {"b": BatchDiscriminator(2, 10, nb, 16), "c": BatchDiscriminator(6, 10, nb, 16)}
    w = {"beta": 0.0, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_b": 1.0, "lambda_c": 0.1, "lambda_n": 0.0}
    z = _z3(b, dims)
    out = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, w, view_pairs_c=(("C", "N"),))
    out["view_c"].backward()
    assert z["C"]["c"].grad.abs().sum() > 0 and z["N"]["c"].grad.abs().sum() > 0
    assert z["S"]["c"].grad is None


def test_pvil3_mix_slot_and_task_c_weight():
    torch.manual_seed(0)
    b, nb, dims = 16, 3, {"c": 6, "n": 4, "b": 2}
    z_pert = torch.randn(b, 10)
    labels, bid = torch.arange(b) % 4, torch.arange(b) % nb
    discs = {"b": BatchDiscriminator(2, 10, nb, 16), "c": BatchDiscriminator(6, 10, nb, 16)}
    w = {"beta": 0.5, "lambda_view": 1.0, "lambda_null": 1.0, "lambda_b": 1.0, "lambda_c": 0.1, "lambda_n": 0.0}
    z = _z3(b, dims)
    z["M"] = {k: torch.randn(b, d, requires_grad=True) for k, d in dims.items()}
    torch.manual_seed(1)
    base = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0, w)
    assert base["task_M"] == 0 and z["M"]["c"].grad is None
    torch.manual_seed(1)
    on = pvil3_loss(z, z_pert, labels, bid, torch.tensor(0.1), discs, 1.0,
                    {**w, "lambda_mix": 1.0, "task_c_weight": 0.0})
    assert torch.allclose(on["total"], base["total"] - base["task_C"] + on["task_M"], atol=1e-5)
    on["task_M"].backward()
    assert z["M"]["c"].grad.abs().sum() > 0 and z["M"]["n"].grad.abs().sum() > 0 and z["M"]["b"].grad is None


from pathlib import Path  # noqa: E402

from pvil.losses.pvil import B2_MIX_VIEWS, check_v4, needs_pairs  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
W4 = {"beta": 0.0, "task_c_weight": 0.0, "lambda_mix": 1.0, "lambda_b": 0.0, "lambda_c": 0.0, "lambda_n": 0.0,
      "lambda_cat": 0.0, "lambda_task_n": 0.0}


def _v4_inputs(b=16, dims=None):
    dims = dims or {"c": 6, "n": 4, "b": 2}
    z = _z3(b, dims)
    z["M"] = {k: torch.randn(b, d, requires_grad=True) for k, d in dims.items()}
    return z, torch.randn(b, 10), torch.arange(b) % 4, torch.arange(b) % 3


def test_v4_struct_without_pairs_is_task_m_only():
    torch.manual_seed(0)
    z, z_pert, lab, bid = _v4_inputs()
    zm = {"M": z["M"]}
    out = pvil3_loss(zm, z_pert, lab, bid, torch.tensor(0.1), {}, 1.0, {**W4, "lambda_view": 0.0, "lambda_null": 0.0},
                     null_mode="share")
    assert torch.equal(out["total"], out["task_M"]) and out["task_M"] > 0
    assert all(float(out[k]) == 0 for k in ("task_C", "task_S", "view", "null", "inv_b", "inv_c", "inv_n", "inv_cat"))
    out["total"].backward()
    assert z["M"]["c"].grad.abs().sum() > 0 and z["M"]["n"].grad.abs().sum() > 0 and z["M"]["b"].grad is None
    with pytest.raises(AssertionError):
        pvil3_loss(zm, z_pert, lab, bid, torch.tensor(0.1), {}, 1.0, {**W4, "lambda_view": 0.0, "lambda_null": 0.0,
                                                                     "lambda_b": 0.3}, null_mode="share")


def test_v4_core_and_null_differ_only_by_null_term():
    torch.manual_seed(0)
    z, z_pert, lab, bid = _v4_inputs()
    tau = torch.tensor(0.1)
    p1 = pvil3_loss({"M": z["M"]}, z_pert, lab, bid, tau, {}, 1.0, {**W4, "lambda_view": 0.0, "lambda_null": 0.0}, "share")
    p2 = pvil3_loss(z, z_pert, lab, bid, tau, {}, 1.0, {**W4, "lambda_view": 1.0, "lambda_null": 0.0}, "share")
    p3 = pvil3_loss(z, z_pert, lab, bid, tau, {}, 1.0, {**W4, "lambda_view": 1.0, "lambda_null": 1.0}, "share")
    assert torch.allclose(p2["task_M"], p1["task_M"])
    assert torch.allclose(p2["total"], p2["task_M"] + p2["view"], atol=1e-6)
    assert torch.allclose(p3["total"], p2["total"] + p3["null"], atol=1e-6)
    assert float(p3["null"]) > 0 and all(float(p3[k]) == 0 for k in ("inv_b", "inv_c", "inv_n", "inv_cat"))


def test_needs_pairs_and_check_v4():
    assert not needs_pairs({**W4, "lambda_view": 0.0, "lambda_null": 0.0})
    assert needs_pairs({**W4, "lambda_view": 1.0, "lambda_null": 0.0})
    assert needs_pairs({**W4, "lambda_view": 0.0, "lambda_null": 1.0})
    assert needs_pairs({"beta": 0.5, "lambda_view": 0.0, "lambda_null": 0.0})
    check_v4({**W4, "lambda_view": 1.0}, B2_MIX_VIEWS)
    for bad in ({"beta": 0.5}, {"task_c_weight": 1.0}, {"lambda_mix": 0.5}, {"lambda_b": 0.3}, {"lambda_c": 0.1},
                {"lambda_cat": 3.0}, {"lambda_n": 0.1}, {"lambda_task_n": 0.5}):
        with pytest.raises(ValueError):
            check_v4({**W4, **bad}, B2_MIX_VIEWS)
    with pytest.raises(ValueError):
        check_v4(W4, ("C", "S"))


def test_build_pair_rows_are_the_same_cell_under_augmentation():
    torch.manual_seed(0)
    b = 4
    img = torch.randint(1, 255, (b, 2, 16, 16), dtype=torch.uint8)
    nuc = torch.zeros(b, 16, 16, dtype=torch.bool)
    cell = torch.zeros(b, 16, 16, dtype=torch.bool)
    for i in range(b):
        cell[i, 2 + i:9 + i, 3:12] = True
        nuc[i, 4 + i:7 + i, 5:9] = True
    cell_all = cell.clone()
    cell_all[:, 13:16, 0:3] = True
    gen = torch.Generator().manual_seed(3)
    aug = {**AUG, "rotate_deg": [0, 0]}
    xs = build_pair(img, nuc, cell, views=("C", "N", "S"), dna_idx=0, size=16, augment=aug, gen=gen,
                    masks_all=(nuc.clone(), cell_all))
    for i in range(b):
        s, c = xs["S"][i], xs["C"][i]
        on = s[1] > 1e-4
        assert on.sum() >= 50 and torch.allclose(s[1][on], c[1][on], atol=1e-4)
        assert not torch.allclose(xs["S"][(i + 1) % b][1][on], c[1][on], atol=1e-3)


def _tiny_store_table(tmp_path, sources=("b1", "b2", "b3", "b4"), heldout="b4"):
    rows = []
    for src in sources:
        for lab in ["p0", "p1", CONTROL_LABEL]:
            rows.append({"label": lab, "source": src, "is_heldout_batch": src == heldout,
                         "role": "control" if lab == CONTROL_LABEL else "perturbation"})
    c = pd.DataFrame(rows).assign(crop_index=lambda d: np.arange(len(d)), well_key="w", plate_key="p",
                                  fov_n_cells=lambda d: np.arange(len(d)) + 10)
    c.to_parquet(tmp_path / "cells.parquet")
    (tmp_path / "meta.json").write_text(json.dumps({"n": len(c), "n_channels": 2, "crop_size": 8}))
    return c


def test_lobo_override_moves_heldout_and_drops_excluded(tmp_path):
    c = _tiny_store_table(tmp_path)
    store = CropStore(tmp_path, val_batch="b2", heldout_batch="b1", exclude_sources=["b4"])
    src = c.source.to_numpy()
    assert set(src[store.indices("heldout", allow_test=True)]) == {"b1"}
    assert set(src[store.indices("train")]) == {"b3"}
    assert set(src[store.indices("val")]) == {"b2"}
    assert set(src[store.indices("dev")]) == {"b2", "b3"}
    assert set(src[store.indices("all", allow_test=True)]) == {"b1", "b2", "b3"}
    trn = c.fov_n_cells[c.source == "b3"]
    assert store.density_range == (trn.min(), trn.max())
    assert store.n_perts == 2


def test_lobo_override_rejects_overlaps(tmp_path):
    _tiny_store_table(tmp_path)
    for kw in ({"val_batch": "b2", "heldout_batch": "b2"},
               {"val_batch": "b2", "heldout_batch": "b1", "exclude_sources": ["b1"]},
               {"val_batch": "b2", "heldout_batch": "b1", "exclude_sources": ["b2"]},
               {"val_batch": "b2", "heldout_batch": "nope"}):
        with pytest.raises(ValueError):
            CropStore(tmp_path, **kw)


def test_run_split_interlock_requires_sealed_batch_excluded(tmp_path):
    from pvil.data.splits import apply_split, run_split
    repo = tmp_path / "repo"
    (repo / "configs/splits").mkdir(parents=True)
    (repo / "configs/splits/ds.yaml").write_text("dataset: ds\nval_batch: B1\nheldout_batch: [B9]\n")
    base = {"dataset": "ds", "protocol": "P-strict"}
    assert run_split(OmegaConf.create(base), repo) == ("B1", None, ())
    ov = {**base, "split_override": {"val_batch": "B1", "heldout_batch": "B3"}}
    with pytest.raises(ValueError, match="sealed batch"):
        run_split(OmegaConf.create(ov), repo)
    ov["split_override"]["exclude_sources"] = ["B9"]
    assert run_split(OmegaConf.create(ov), repo) == ("B1", "B3", ("B9",))
    with pytest.raises(ValueError):
        run_split(OmegaConf.create({**ov, "protocol": "P-orig"}), repo)
    cells = pd.DataFrame({"source": ["B1", "B3", "B9"], "is_heldout_batch": [False, False, True]})
    out = apply_split(cells, "B3")
    assert len(out) == len(cells) and out.is_heldout_batch.tolist() == [False, True, False]
    assert apply_split(cells, None) is cells
