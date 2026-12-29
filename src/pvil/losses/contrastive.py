"""Symmetric in-log multi-positive InfoNCE.

l_ij = z_i^img . z_j^pert / tau (both L2 normalised); P(i) is every sample in the batch with the same label.
L_i = -log sum_{j in P(i)} exp(l_ij) / sum_k exp(l_ik). The image-to-perturbation and
perturbation-to-image directions are averaged with equal weight.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def multi_positive_infonce(z_img: torch.Tensor, z_pert: torch.Tensor, labels: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    z_img = F.normalize(z_img.float(), dim=-1)
    z_pert = F.normalize(z_pert.float(), dim=-1)
    logits = z_img @ z_pert.T / tau
    pos = labels[:, None] == labels[None, :]
    neg_inf = torch.finfo(logits.dtype).min

    def one_side(lg):
        return -(torch.logsumexp(lg.masked_fill(~pos, neg_inf), 1) - torch.logsumexp(lg, 1)).mean()

    return 0.5 * (one_side(logits) + one_side(logits.T))


class LearnableTemperature(nn.Module):
    """Learn tau directly (initialised at 0.1), clamped to [lo, hi] when used."""

    def __init__(self, init: float, clamp: tuple[float, float]):
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(float(init)))
        self.lo, self.hi = clamp

    def forward(self) -> torch.Tensor:
        return self.tau.clamp(self.lo, self.hi)
