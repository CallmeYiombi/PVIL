"""Deep CORAL (Sun & Saenko, 2016) in its multi-domain form: match the embedding covariance of
each training batch present in the minibatch.

L is the mean over batch pairs (i, j) of ||Cov_i - Cov_j||_F^2 / (4 d^2). Batches with fewer than
two samples are dropped.
BalancedBatchSampler cycles through batches within a perturbation, so a minibatch holds several
training batches.
"""

from __future__ import annotations

import torch


def coral_loss(z: torch.Tensor, batch_ids: torch.Tensor, min_count: int = 2) -> torch.Tensor:
    z = z.float()
    d = z.shape[1]
    covs = []
    for b in torch.unique(batch_ids):
        zb = z[batch_ids == b]
        if len(zb) < min_count:
            continue
        zc = zb - zb.mean(0, keepdim=True)
        covs.append(zc.T @ zc / (len(zb) - 1))
    if len(covs) < 2:
        return z.new_zeros(())
    c = torch.stack(covs)
    i, j = torch.triu_indices(len(covs), len(covs), 1, device=z.device)
    return ((c[i] - c[j]) ** 2).sum((1, 2)).mean() / (4 * d * d)
