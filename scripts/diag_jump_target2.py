"""TARGET2 flag of each JUMP-CP compound, from the subset definition without the test batch."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]


def target2_flags() -> pd.Series:
    held = [str(s) for s in OmegaConf.load(REPO / "configs/splits/jump_cp.yaml").heldout_batch]
    w = pd.read_csv(REPO / "configs/data/jump_cp_wells.csv.gz",
                    usecols=["Metadata_Source", "Metadata_InChIKey", "role", "is_target2_compound"])
    w = w[~w.Metadata_Source.astype(str).isin(held)]
    return w[w.role != "control"].groupby("Metadata_InChIKey").is_target2_compound.first().astype(bool)
