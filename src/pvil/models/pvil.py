"""The PVIL encoder and its batch discriminator.

The trunk, the channel adapter and the LoRA weights are those of the control encoder
(`cpbg.ImageEncoder`); only the projection head is split into components.
Two components: a cell head phi_c (z_c) and a context head phi_x (z_x), with z = [z_c ; alpha z_x]
(96 + 32).
Three components: the cell z_c, the neighbouring cells z_n and the background z_b, which is used in
training only, with z = [z_c ; alpha z_n] (80 + 48; the 16 dimensions of z_b are discarded).
Either way the retrieval embedding has 128 dimensions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pvil.models.cpbg import GeGLUHead, ImageEncoder


def component_dims(pv) -> dict[str, int]:
    """The `pvil:` block of the config -> the width of each component, in head order.
    Two components: {c, x}. Three components, when `dim_n` is present: {c the cell, n the
    neighbouring cells, b the background}."""
    if pv.get("dim_n") is not None:
        return {"c": int(pv.dim_c), "n": int(pv.dim_n), "b": int(pv.dim_b)}
    return {"c": int(pv.dim_c), "x": int(pv.dim_x)}


def retrieval_components(dims: dict[str, int]) -> tuple[str, ...]:
    """The components that enter the retrieval embedding. The background component z_b absorbs
    background information during training only and is discarded at inference."""
    return tuple(k for k in dims if k != "b")


class SplitHead(nn.Module):
    """CLS -> the components (z_c, z_x) or (z_c, z_n, z_b). forward returns the retrieval components
    concatenated, with alpha applied to the last of them (z_x or z_n).
    Two components give [z_c ; alpha z_x], three give [z_c ; alpha z_n] with z_b left out. The
    module names head_<k> stay compatible with two-component checkpoints (head_c, head_x)."""

    def __init__(self, in_dim: int, dims: dict[str, int]):
        super().__init__()
        self.names = tuple(dims)
        self.retrieve = [self.names.index(k) for k in retrieval_components(dims)]
        for k, d in dims.items():
            setattr(self, f"head_{k}", GeGLUHead(in_dim, d))
        self.alpha = 1.0

    def components(self, h: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f"head_{k}")(h) for k in self.names)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        comps = self.components(h)
        zs = [comps[i] for i in self.retrieve]
        zs[-1] = self.alpha * zs[-1]
        return torch.cat(zs, dim=-1)


class PVILEncoder(ImageEncoder):
    """`model(x)` gives the concatenated embedding, used for inference and evaluation;
    `model.components(x)` gives the tuple of components, used in training."""

    def __init__(self, in_channels: int, backbone: str, lora: dict, dims: dict[str, int], **kw):
        super().__init__(in_channels, backbone, lora, sum(dims[k] for k in retrieval_components(dims)), **kw)
        self.head = SplitHead(self.head.skip.in_features, dims)

    def components(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.head.components(self.features(x))

    def set_alpha(self, alpha: float) -> None:
        self.head.alpha = float(alpha)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma):
        ctx.gamma = gamma
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.gamma * g, None


def grad_reverse(x: torch.Tensor, gamma: float) -> torch.Tensor:
    """Identity in the forward pass; the backward gradient is multiplied by -gamma."""
    return _GradReverse.apply(x, gamma)


def grl_coef(step: int, warmup_steps: int, target: float) -> float:
    """The gradient reversal coefficient, rising linearly from 0 to target over the warmup."""
    return target * min(1.0, step / max(1, warmup_steps))


class BatchDiscriminator(nn.Module):
    """D(z_k, psi(p)) -> logits over the training batches. Conditioning on the perturbation targets
    z independent of b given p.
    With cond_dim = 0 the discriminator is unconditional, D(z), as in DANN, and the cond argument of
    forward is ignored.
    With normalize_input=True, z is L2-normalised before the gradient reversal layer, which
    stabilises training by blocking the path where the encoder inflates the norm of z to raise the
    discriminator cross-entropy without bound. The default, False, keeps the plain behaviour."""

    def __init__(self, z_dim: int, cond_dim: int, n_batches: int, hidden: int = 256, normalize_input: bool = False):
        super().__init__()
        self.cond_dim = cond_dim
        self.normalize_input = normalize_input
        self.net = nn.Sequential(nn.Linear(z_dim + cond_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_batches))

    def forward(self, z: torch.Tensor, cond: torch.Tensor | None, gamma: float) -> torch.Tensor:
        h = z.float()
        if self.normalize_input:
            h = F.normalize(h, dim=-1)
        h = grad_reverse(h, gamma)
        if self.cond_dim:
            h = torch.cat([h, F.normalize(cond.float().detach(), dim=-1)], -1)
        return self.net(h)
