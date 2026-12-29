"""Regularisation terms of the baselines. Each adds one term on top of the control encoder and L_task.

Conditional adversarial: a perturbation-conditioned adversarial batch discriminator on the whole
embedding z through a gradient reversal layer. DANN: the same discriminator without conditioning.
Deep CORAL: covariance alignment across training batches. View mixing changes only the input, so
it has no regularisation term.
The mixed-view-plus-CORAL combination is a diagnostic contrast that separates the contribution of
the PVIL-specific terms; it is not a judged baseline.
L = L_task + lambda * R. The discriminator target is the training-batch index (train.py batch_ids).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pvil.losses.coral import coral_loss

ADVERSARIAL = ("b4", "c1")
MIXED = ("b2", "b2c2")
TYPES = ("b2", "b4", "c1", "c2", "b2c2")


def regularizer(kind: str, z: torch.Tensor, z_pert: torch.Tensor, batch_ids: torch.Tensor, disc, gamma: float) -> dict:
    """Returns {"reg": R, ["disc_acc": discriminator accuracy, for logging]}; view mixing gives R = 0."""
    if kind in ADVERSARIAL:
        logits = disc(z, z_pert if kind == "b4" else None, gamma)
        return {"reg": F.cross_entropy(logits, batch_ids),
                "disc_acc": (logits.argmax(-1) == batch_ids).float().mean().detach()}
    if kind in ("c2", "b2c2"):
        return {"reg": coral_loss(z, batch_ids)}
    if kind == "b2":
        return {"reg": z.new_zeros(())}
    raise ValueError(f"unknown baseline: {kind}")
