"""Quality control and cell sampling.

Quality control: a cell is dropped if its nucleus area, its cytoplasm area or the ratio of the two
falls outside the [q_lo, q_hi] quantiles of the whole pool.
Sampling:
  treated wells: n cells drawn uniformly from the cells that pass quality control, per
  (perturbation label, source) pair, or all of them when there are fewer.
  control wells: per well, as many as the mean number sampled per treated well, or all of them
  when there are fewer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

QC_COLS = ("nuc_area", "cyto_area", "nuc_cyto_ratio")


def qc_filter(cells: pd.DataFrame, q_lo: float, q_hi: float, cols=QC_COLS) -> tuple[pd.Series, dict]:
    """Return a boolean Series of pass/fail and the quantile bounds used; the input pool has already
    had border cells removed."""
    keep = pd.Series(True, index=cells.index)
    bounds = {}
    for c in cols:
        lo, hi = cells[c].quantile([q_lo, q_hi])
        bounds[c] = (float(lo), float(hi))
        keep &= cells[c].between(lo, hi) & cells[c].notna()
    return keep, bounds


def sample_cells(cells: pd.DataFrame, n_per_pert_source: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """cells holds the cells that passed quality control, with the columns role, label, source and
    well_key; rows with role == exclude are removed beforehand."""
    rng = np.random.default_rng(seed)
    cells = cells.assign(_u=rng.random(len(cells))).sort_values("_u")
    treat = cells[cells.role == "perturbation"].groupby(["label", "source"], sort=False).head(n_per_pert_source)
    n_treat_wells = cells.loc[cells.role == "perturbation", "well_key"].nunique()
    per_well = int(round(len(treat) / max(n_treat_wells, 1)))
    ctrl = cells[cells.role == "control"].groupby("well_key", sort=False).head(per_well)
    out = pd.concat([treat, ctrl]).drop(columns="_u")
    short = treat.groupby(["label", "source"]).size()
    info = {
        "n_treatment_cells": int(len(treat)), "n_control_cells": int(len(ctrl)),
        "control_cells_per_well": per_well, "n_treatment_wells": int(n_treat_wells),
        "n_control_wells_covered": int(ctrl.well_key.nunique()),
        "n_pert_source_pairs": int(len(short)),
        "n_pert_source_pairs_short": int((short < n_per_pert_source).sum()),
    }
    return out.sort_index(), info
