"""Cross-batch CORAL alignment term."""

import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from pvil.baselines.regularizers import MIXED, TYPES, regularizer
from pvil.losses.coral import coral_loss
from pvil.losses.pvil import ALIGN_COMPS, check_align_opts, check_v4, needs_pairs, pvil3_loss

REPO = Path(__file__).resolve().parents[1]
W4 = {"beta": 0.0, "task_c_weight": 0.0, "lambda_mix": 1.0, "lambda_b": 0.0, "lambda_c": 0.0, "lambda_n": 0.0,
      "lambda_cat": 0.0, "lambda_task_n": 0.0, "lambda_view": 0.5, "lambda_null": 0.0}


def _z(B=24, seed=0):
    torch.manual_seed(seed)
    dims = {"c": 6, "n": 4, "b": 2}
    z = {v: {k: torch.randn(B, d, requires_grad=True) for k, d in dims.items()} for v in ("C", "N", "S", "M")}
    zp, lab, bid = torch.randn(B, 10), torch.arange(B) % 4, (torch.arange(B) // 4) % 3
    return z, zp, lab, bid, torch.tensor(0.1)


def test_zero_lambda_is_unchanged():
    z, zp, lab, bid, tau = _z()
    base = pvil3_loss(z, zp, lab, bid, tau, {}, 1.0, W4, "share")
    off = pvil3_loss(z, zp, lab, bid, tau, {}, 1.0, W4 | {"lambda_align": 0.0}, "share", align_view="S", align_comps=("c",))
    assert float(off["align"]) == 0.0
    assert torch.equal(off["total"], base["total"])


@pytest.mark.parametrize("view,comps", [("C", ("c", "n")), ("S", ("c",))])
def test_align_term_matches_coral_on_selected_embedding(view, comps):
    z, zp, lab, bid, tau = _z()
    lam = 3.0e5
    base = pvil3_loss(z, zp, lab, bid, tau, {}, 1.0, W4, "share")
    out = pvil3_loss(z, zp, lab, bid, tau, {}, 1.0, W4 | {"lambda_align": lam}, "share", align_view=view, align_comps=comps)
    e = torch.cat([z[view][k] for k in comps], -1)
    assert torch.allclose(out["align"], coral_loss(e, bid))
    assert float(out["align"].detach()) > 0
    assert torch.allclose(out["total"], base["total"] + lam * out["align"], rtol=1e-5)
    others = [z[v][k] for v in ("C", "N", "S", "M") for k in ("c", "n", "b") if not (v == view and k in comps)]
    grads = torch.autograd.grad(out["align"], [z[view][k] for k in comps] + others, allow_unused=True)
    assert all(g is not None and g.abs().sum() > 0 for g in grads[:len(comps)])
    assert all(g is None or g.abs().sum() == 0 for g in grads[len(comps):])


def test_options_and_pairs():
    for view, comps in (("C", ("c", "n")), ("S", ("c",)), ("C", ("c",)), ("S", ("c", "n"))):
        check_align_opts(view, comps)
    for view, comps in (("N", ("c", "n")), ("M", ("c",)), ("C", ("n",)), ("C", ("n", "c")), ("C", ("c", "n", "b"))):
        with pytest.raises(ValueError):
            check_align_opts(view, comps)
    assert ("c", "n") in ALIGN_COMPS
    w = W4 | {"lambda_view": 0.0, "lambda_align": 1.0}
    assert needs_pairs(w)
    check_v4(w, ("C", "S", "CD", "SD"))
    z, zp, lab, bid, tau = _z()
    with pytest.raises(AssertionError):
        pvil3_loss({"M": z["M"]}, zp, lab, bid, tau, {}, 1.0, w, "share")


def test_b2c2_regularizer_is_coral():
    assert "b2c2" in TYPES and "b2c2" in MIXED and "b2" in MIXED and "c2" not in MIXED
    torch.manual_seed(0)
    z, zp, bid = torch.randn(32, 8), torch.randn(32, 8), torch.arange(32) % 4
    assert torch.equal(regularizer("b2c2", z, zp, bid, None, 0.0)["reg"], coral_loss(z, bid))
    assert torch.equal(regularizer("b2c2", z, zp, bid, None, 0.0)["reg"], regularizer("c2", z, zp, bid, None, 0.0)["reg"])


def test_load_config_rejects_unset_values(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    from train import load_config
    p = tmp_path / "x.yaml"
    p.write_text((REPO / "configs/HP/trials/pvil11_t2_jump_cp.yaml").read_text().replace("lambda_align: 100000.0", "lambda_align: ???"))
    with pytest.raises(ValueError, match="lambda_align"):
        load_config(str(p))
    assert float(load_config(str(REPO / "configs/HP/trials/pvil11_t2_jump_cp.yaml")).pvil.lambda_align) == 1.0e5
