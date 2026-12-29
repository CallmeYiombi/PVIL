"""ECFP4 count fingerprints for compounds: Morgan radius 2, 2048 bits, chirality-aware, log(1+count)."""

from __future__ import annotations

import numpy as np


def ecfp_log1p(smiles: str, radius: int = 2, n_bits: int = 2048, chirality: bool = True) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES: {smiles}")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=chirality)
    return np.log1p(gen.GetCountFingerprintAsNumPy(mol).astype(np.float64)).astype(np.float32)


def canonical(smiles: str) -> str:
    from rdkit import Chem

    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
