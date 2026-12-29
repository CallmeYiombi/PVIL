"""Rules for selecting the approximate JUMP-CP (cpg0016) subset.

The benchmark paper reports only 1,466 compounds, 10 sources, 28,003 wells including controls, and
source_4 as the held-out batch, so the subset is reconstructed by the rules below.
Rules:
  1. Filter by source and plate type (source_2 to source_11, COMPOUND and TARGET2).
  2. The compounds are the non-control TARGET2 compounds together with the compounds that appear in
     at least min_sources sources; controls are excluded.
  3. Treated wells: at most cap wells are drawn at random per (compound, source) pair.
  4. Negative controls (DMSO) are drawn evenly across the plates that hold treated wells, up to
     total_wells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["Metadata_Source", "Metadata_Plate", "Metadata_Well"]


def select_subset(wells: pd.DataFrame, plates: pd.DataFrame, compound_ids: set[str], control_ids: set[str], *,
                  negcon_id: str, sources: list[str], plate_types: list[str], target_plate_type: str,
                  min_sources: int, cap: int, total_wells: int, seed: int) -> pd.DataFrame:
    """wells: Metadata_Source/Plate/Well/JCP2022. plates: Metadata_Source/Plate/Batch/PlateType.

    Returns the selected wells with Metadata_Batch, Metadata_PlateType, role in
    {treatment, negcon} and is_target2_compound.
    """
    w = wells.merge(plates[["Metadata_Source", "Metadata_Plate", "Metadata_Batch", "Metadata_PlateType"]],
                    on=["Metadata_Source", "Metadata_Plate"], how="inner")
    w = w[w.Metadata_Source.isin(sources) & w.Metadata_PlateType.isin(plate_types)]
    w = w.sort_values(KEY).reset_index(drop=True)

    treated = w[w.Metadata_JCP2022.isin(compound_ids) & ~w.Metadata_JCP2022.isin(control_ids)]
    target2 = set(treated.loc[treated.Metadata_PlateType == target_plate_type, "Metadata_JCP2022"])
    n_src = treated.groupby("Metadata_JCP2022").Metadata_Source.nunique()
    chosen = target2 | set(n_src[n_src >= min_sources].index)

    pool = treated[treated.Metadata_JCP2022.isin(chosen)]
    pool = pool.sample(frac=1.0, random_state=seed)
    treat = pool.groupby(["Metadata_JCP2022", "Metadata_Source"], sort=False).head(cap)

    n_neg = total_wells - len(treat)
    if n_neg < 0:
        raise ValueError(f"{len(treat)} treated wells exceed total_wells {total_wells}; lower cap")
    neg_pool = w[(w.Metadata_JCP2022 == negcon_id) & w.Metadata_Plate.isin(treat.Metadata_Plate.unique())]
    if len(neg_pool) < n_neg:
        raise ValueError(f"only {len(neg_pool)} DMSO candidates for the {n_neg} needed")
    rng = np.random.default_rng(seed)
    neg_pool = neg_pool.assign(_u=rng.random(len(neg_pool)))
    neg_pool = neg_pool.sort_values(["Metadata_Plate", "_u"])
    neg_pool["_rank"] = neg_pool.groupby("Metadata_Plate").cumcount()
    neg = neg_pool.sort_values(["_rank", "_u"]).head(n_neg).drop(columns=["_u", "_rank"])

    out = pd.concat([treat.assign(role="treatment"), neg.assign(role="negcon")], ignore_index=True)
    out["is_target2_compound"] = out.Metadata_JCP2022.isin(target2)
    return out.sort_values(KEY).reset_index(drop=True)


def summarize(sel: pd.DataFrame, held_out_source: str) -> dict:
    t = sel[sel.role == "treatment"]
    held = t[t.Metadata_Source == held_out_source]
    return {
        "n_wells": int(len(sel)),
        "n_treatment_wells": int(len(t)),
        "n_negcon_wells": int((sel.role == "negcon").sum()),
        "n_compounds": int(t.Metadata_JCP2022.nunique()),
        "n_target2_compounds": int(t.loc[t.is_target2_compound, "Metadata_JCP2022"].nunique()),
        "n_sources": int(sel.Metadata_Source.nunique()),
        "n_plates": int(sel.Metadata_Plate.nunique()),
        "held_out_source": held_out_source,
        "held_out_query_compounds": int(held.Metadata_JCP2022.nunique()),
        "held_out_wells": int((sel.Metadata_Source == held_out_source).sum()),
        "wells_per_source": {k: int(v) for k, v in sel.groupby("Metadata_Source").size().items()},
    }
