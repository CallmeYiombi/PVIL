"""Intensity normalisation of uint16 crops (JUMP-CP).

For each plate, the lower and upper per-channel quantiles (lo, hi) are taken over all crop pixels
of that plate; values are clipped to them and mapped to uint8 in [0, 255].
No sampling is involved, so this is deterministic. The same label-free rule is applied to every
plate, and a held-out plate uses the statistics of its own crops only: training-batch statistics
are never carried into a held-out plate, nor the other way round.
"""

from __future__ import annotations

import numpy as np


def plate_quantile_to_u8(x: np.ndarray, q: tuple[float, float] = (0.1, 99.9)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x [N, C, s, s] of integers -> (uint8 [N, C, s, s], lo [C], hi [C]); q is a percentile in 0-100."""
    n, c = x.shape[:2]
    flat = x.transpose(1, 0, 2, 3).reshape(c, -1)
    lo, hi = np.percentile(flat, q, axis=1).astype(np.float64)
    hi = np.maximum(hi, lo + 1.0)
    y = (x.astype(np.float32) - lo[None, :, None, None].astype(np.float32)) / (hi - lo)[None, :, None, None].astype(np.float32)
    out = np.rint(np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out, lo, hi
