import torch

from pvil.baselines.regularizers import regularizer
from pvil.data.views import build_mixed, make_view, to_input
from pvil.losses.coral import coral_loss
from pvil.models.pvil import BatchDiscriminator


def test_coral_zero_for_same_distribution_positive_for_different():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(400, 8, generator=g)
    b = torch.arange(400) % 2
    assert coral_loss(z, b) < 0.01
    z2 = z.clone()
    z2[b == 1] *= 3.0
    assert coral_loss(z2, b) > 10 * coral_loss(z, b)
    assert coral_loss(z, torch.zeros(400, dtype=torch.long)) == 0


def test_coral_skips_singleton_batches():
    z = torch.randn(5, 4)
    assert coral_loss(z, torch.tensor([0, 0, 1, 1, 2])).isfinite()


def test_unconditional_discriminator_ignores_cond_and_reverses_grad():
    d = BatchDiscriminator(8, 0, 3, hidden=16)
    z = torch.randn(4, 8, requires_grad=True)
    out = d(z, None, 1.0)
    assert out.shape == (4, 3)
    out.sum().backward()
    g_rev = z.grad.clone()
    z.grad = None
    d(z, None, 0.0).sum().backward()
    assert torch.allclose(z.grad, torch.zeros_like(z.grad)) and g_rev.abs().sum() > 0


def test_regularizer_kinds():
    torch.manual_seed(0)
    z, zp = torch.randn(16, 8, requires_grad=True), torch.randn(16, 8)
    bid = torch.arange(16) % 4
    for kind, disc in (("b4", BatchDiscriminator(8, 8, 4, 16)), ("c1", BatchDiscriminator(8, 0, 4, 16))):
        out = regularizer(kind, z, zp, bid, disc, 1.0)
        assert out["reg"].isfinite() and 0 <= out["disc_acc"] <= 1
    assert regularizer("c2", z, zp, bid, None, 0.0)["reg"] >= 0
    assert regularizer("b2", z, zp, bid, None, 0.0)["reg"] == 0


def test_build_mixed_uses_one_view_per_sample():
    s = 32
    yy, xx = torch.meshgrid(torch.arange(s), torch.arange(s), indexing="ij")
    cell = (((yy - 16) ** 2 + (xx - 16) ** 2) <= 64).expand(64, s, s)
    nuc = (((yy - 16) ** 2 + (xx - 16) ** 2) <= 16).expand(64, s, s)
    img = (torch.rand(64, 6, s, s) * 200 + 20).to(torch.uint8)
    dens = torch.rand(64)
    patch = {"size": 4, "inset": 2}
    g = torch.Generator().manual_seed(0)
    y, pick = build_mixed(img, nuc, cell, views=("C", "S", "CD", "SD"), dna_idx=0, size=s, augment=None, gen=g,
                          density=dens, patch=patch)
    assert set(pick.tolist()) == {0, 1, 2, 3}
    x, n, c = to_input(img, nuc, cell, s)
    for i, v in enumerate(("C", "S", "CD", "SD")):
        sel = pick == i
        assert torch.equal(y[sel], make_view(x[sel], n[sel], c[sel], v, 0, dens[sel], patch))
