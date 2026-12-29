"""Published-backbone wrappers, without downloading weights."""
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pvil.models.foundation import SubCellAdapter, build_image_encoder, family_of  # noqa: E402


def test_subcell_adapter_slots():
    names = ["DNA", "RNA", "ER", "AGP", "Mito"]
    a = SubCellAdapter(5, names.index("DNA"), names.index("ER"))
    w = a.conv.weight.view(3, 5)
    assert torch.equal(w[0], torch.tensor([0., 0., 1., 0., 0.]))
    assert torch.equal(w[1], torch.tensor([1., 0., 0., 0., 0.]))
    assert torch.allclose(w[2], torch.tensor([0., 1 / 3, 0., 1 / 3, 1 / 3]))
    x = torch.rand(2, 5, 16, 16)
    y = a(x)
    assert y.shape == (2, 4, 16, 16)
    assert torch.equal(y[:, 0], torch.zeros(2, 16, 16))
    assert torch.allclose(y[:, 1:].amin((2, 3)), torch.zeros(2, 3), atol=1e-6)
    assert torch.allclose(y[:, 1:].amax((2, 3)), torch.ones(2, 3), atol=1e-6)
    y.sum().backward()
    assert torch.isfinite(a.conv.weight.grad).all()


def test_family_default_and_invalid():
    assert family_of(OmegaConf.create({"backbone": "x"})) == "dinov3"
    assert family_of(OmegaConf.create({"family": "subcell"})) == "subcell"
    with pytest.raises(ValueError):
        family_of(OmegaConf.create({"family": "resnet"}))


def test_dinov3_path_unchanged():
    cfg = OmegaConf.create({"model": {"backbone": "vit_base_patch16_dinov3.lvd1689m", "lora": {"r": 8, "alpha": 16, "dropout": 0.1,
                            "target_modules": "t"}, "image_head": {"out_dim": 128}}})
    with mock.patch("pvil.models.foundation.ImageEncoder") as ie:
        build_image_encoder(cfg, 5, channel_names=["a"] * 5, grad_checkpointing=True)
    ie.assert_called_once_with(5, "vit_base_patch16_dinov3.lvd1689m", {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": "t"},
                               128, grad_checkpointing=True)
    with pytest.raises(ValueError):
        build_image_encoder(cfg, 5, frozen=True)
