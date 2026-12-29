"""Precompute the ECFP4 perturbation embeddings of the compounds.

Run: source scripts/env.sh && python scripts/make_ecfp4.py configs/pert_emb/jump_cp.yaml
The labels are the perturbation InChIKeys of the crop table and the SMILES come from the JUMP
compound.csv.gz.
When one InChIKey carries several SMILES, their canonical forms have to agree, and it is an error if
they do not.
The string substitutions of `smiles_fixes` in the config are applied only to SMILES that RDKit cannot
parse, and the list of them is recorded in the json.
Output: <pert_emb_dir>/<name>.npz with labels, emb[P, n_bits] and smiles, plus a .json holding the
settings, the hash of the source file and the RDKit version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.data.ecfp import canonical, ecfp_log1p  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = OmegaConf.load(args.config)
    assert cfg.transform == "log1p_count", cfg.transform
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    cells = pd.read_parquet(Path(paths.crops_dir) / cfg.crops_dataset / "cells.parquet", columns=["role", "label"])
    keys = sorted(cells.loc[cells.role == "perturbation", "label"].unique())

    comp = pd.read_csv(cfg.sources.compound_csv, usecols=["Metadata_InChIKey", "Metadata_SMILES"]).dropna()
    comp = comp[comp.Metadata_InChIKey.isin(keys)]
    missing = sorted(set(keys) - set(comp.Metadata_InChIKey))
    if missing:
        raise SystemExit(f"{len(missing)} InChIKeys without SMILES: {missing[:10]}")
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    fixed = []

    def repair(smi: str) -> str:
        if Chem.MolFromSmiles(smi) is not None:
            return smi
        new = smi
        for a, b in (cfg.get("smiles_fixes") or {}).items():
            new = new.replace(a, b)
        if Chem.MolFromSmiles(new) is None:
            raise SystemExit(f"SMILES that does not parse and has no fix: {smi}")
        fixed.append({"original": smi, "fixed": new})
        return new

    comp["Metadata_SMILES"] = comp.Metadata_SMILES.map(repair)
    comp["canon"] = comp.Metadata_SMILES.map(canonical)
    multi = comp.groupby("Metadata_InChIKey").canon.nunique()
    if (multi > 1).any():
        raise SystemExit(f"InChIKeys with more than one canonical SMILES: {multi[multi > 1].index.tolist()}")
    smi = comp.drop_duplicates("Metadata_InChIKey").set_index("Metadata_InChIKey").canon.loc[keys]

    emb = np.stack([ecfp_log1p(s, cfg.radius, cfg.n_bits, cfg.chirality) for s in smi])
    zero = [k for k, e in zip(keys, emb) if not e.any()]
    assert not zero, f"compounds with an all-zero fingerprint: {zero}"

    import rdkit

    out = Path(paths.pert_emb_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{cfg.name}.npz", labels=np.array(keys), emb=emb, smiles=smi.to_numpy())
    src = Path(cfg.sources.compound_csv)
    info = {"name": cfg.name, "radius": cfg.radius, "n_bits": cfg.n_bits, "chirality": cfg.chirality,
            "transform": cfg.transform, "n_compounds": len(keys), "dim": int(emb.shape[1]),
            "n_inchikey_with_multiple_smiles_rows": int((comp.groupby("Metadata_InChIKey").size() > 1).sum()),
            "smiles_fixed": [dict(f, inchikey=k) for f in fixed
                             for k in comp.loc[comp.Metadata_SMILES == f["fixed"], "Metadata_InChIKey"].unique()],
            "mean_nonzero_bits": float((emb > 0).sum(1).mean()), "rdkit_version": rdkit.__version__,
            "sources_sha256": {"compound_csv": hashlib.sha256(src.read_bytes()).hexdigest()}}
    (out / f"{cfg.name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
