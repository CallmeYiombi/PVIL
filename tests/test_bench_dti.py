"""Compound-gene interaction metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from bench_dti import ACT_THR, MIN_NEG, dti, profiles, sample_for_compound, similarities  # noqa: E402


def _truth(compound: str, actives: list[str], weak: list[str] | None = None) -> pd.DataFrame:
    rows = [{"treatment": compound, "gene_symbol": g, "nM_value": 10.0} for g in actives]
    rows += [{"treatment": compound, "gene_symbol": g, "nM_value": 5000.0} for g in (weak or [])]
    return pd.DataFrame(rows)


def test_perfect_ranking_gives_ap_one():
    genes = [f"G{i}" for i in range(40)]
    actives = ["G0", "G1"]
    truth = pd.concat([_truth("C1", actives),
                       pd.DataFrame([{"treatment": "Cx", "gene_symbol": g, "nM_value": 10.0} for g in genes])])
    sim = pd.DataFrame(0.1, index=pd.MultiIndex.from_tuples([("C1", 1.0)], names=["treatment", "concentration"]),
                       columns=pd.Index(genes, name="gene"))
    sim.loc[("C1", 1.0), actives] = 0.9
    res = dti(truth[truth.treatment == "C1"].reset_index(drop=True).pipe(
        lambda d: pd.concat([d, pd.DataFrame([{"treatment": "C1", "gene_symbol": g, "nM_value": 1e9} for g in genes[2:]])])),
        sim)
    assert res["max"]["average_precision"] == pytest.approx(1.0)
    assert res["max"]["auc_roc"] == pytest.approx(1.0)


def test_uninformative_scores_sit_near_positive_rate():
    genes = [f"G{i}" for i in range(40)]
    truth = pd.DataFrame([{"treatment": "C1", "gene_symbol": g, "nM_value": 10.0 if g in ("G0", "G1") else 1e9}
                          for g in genes])
    sim = pd.DataFrame(0.5, index=pd.MultiIndex.from_tuples([("C1", 1.0)], names=["treatment", "concentration"]),
                       columns=pd.Index(genes, name="gene"))
    res = dti(truth, sim)
    assert res["max"]["average_precision"] == pytest.approx(2 / 22, abs=0.02)
    assert res["max"]["auc_roc"] == pytest.approx(0.5, abs=0.01)


def test_negative_sampling_follows_efaar_rules():
    pool = {f"G{i}" for i in range(60)}
    item = _truth("C1", ["G0", "G1", "G2"], weak=["G3", "G4"])
    items, labels = sample_for_compound(item, pool)
    assert list(items[labels == 1]) == ["G0", "G1", "G2"]
    assert labels.sum() == 3 and len(items) == 3 + MIN_NEG
    assert not ({"G3", "G4"} & set(items[labels == 0]))
    assert sample_for_compound(_truth("C1", [], weak=["G3"]), pool)[0].size == 0
    assert sample_for_compound(item, {"G0", "G1", "G2", "G5"})[0].size == 0
    assert item.nM_value.min() <= ACT_THR


def test_profiles_average_by_entity_and_drop_controls():
    meta = pd.DataFrame({
        "kind": ["CRISPR", "CRISPR", "CRISPR", "COMPOUND", "COMPOUND", "COMPOUND"],
        "role": ["perturbation", "perturbation", "control", "perturbation", "perturbation", "control"],
        "label": ["TP53", "TP53", "ctrl", "aspirin", "aspirin", "ctrl"],
        "concentration": [np.nan, np.nan, np.nan, 1.0, 1.0, 10.0]})
    x = np.array([[1.0, 0], [3.0, 0], [99, 99], [0, 2.0], [0, 4.0], [99, 99]])
    gene, comp = profiles(meta, x)
    assert list(gene.index) == ["TP53"] and gene.to_numpy()[0].tolist() == [2.0, 0.0]
    assert list(comp.index) == [("aspirin", 1.0)] and comp.to_numpy()[0].tolist() == [0.0, 3.0]


def test_similarities_are_absolute_cosine():
    comp = pd.DataFrame([[1.0, 0.0]], index=pd.MultiIndex.from_tuples([("C1", 1.0)], names=["treatment", "concentration"]))
    gene = pd.DataFrame([[-1.0, 0.0], [0.0, 1.0]], index=pd.Index(["G0", "G1"], name="gene"))
    s = similarities(comp, gene)
    assert s.loc[("C1", 1.0), "G0"] == pytest.approx(1.0)
    assert s.loc[("C1", 1.0), "G1"] == pytest.approx(0.0, abs=1e-12)
