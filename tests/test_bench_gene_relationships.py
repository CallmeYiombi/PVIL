"""Relationship recall."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_gene_relationships import MIN_PAIRS, THRS, recall  # noqa: E402


def genes(n):
    return [f"G{i}" for i in range(n)]


def test_known_pairs_at_the_top_give_recall_one():
    rng = np.random.default_rng(0)
    g = genes(60)
    p = rng.normal(size=(60, 8))
    p[:2 * MIN_PAIRS:2] = p[1:2 * MIN_PAIRS:2]
    pairs = pd.DataFrame({"entity1": g[0:2 * MIN_PAIRS:2], "entity2": g[1:2 * MIN_PAIRS:2]})
    r = recall(g, p, pairs)
    assert r["n_pairs"] == MIN_PAIRS
    assert all(r[f"recall_{a}_{b}"] == 1.0 for a, b in THRS)


def test_random_pairs_sit_near_the_tail_rate():
    rng = np.random.default_rng(1)
    g = genes(120)
    p = rng.normal(size=(120, 16))
    i, j = rng.integers(0, 120, 400), rng.integers(0, 120, 400)
    pairs = pd.DataFrame({"entity1": [g[a] for a in i], "entity2": [g[b] for b in j]})
    r = recall(g, p, pairs)
    assert r["n_pairs"] >= MIN_PAIRS
    assert abs(r["recall_0.05_0.95"] - 0.1) < 0.06


def test_pairs_outside_the_map_and_duplicates_are_dropped():
    rng = np.random.default_rng(2)
    g = genes(40)
    p = rng.normal(size=(40, 8))
    pairs = pd.DataFrame({"entity1": ["G0", "G1", "G0", "NOPE", "G5"],
                          "entity2": ["G1", "G0", "G1", "G2", "G5"]})
    assert recall(g, p, pairs)["n_pairs"] == 1


def test_too_few_pairs_gives_none():
    rng = np.random.default_rng(3)
    g = genes(30)
    p = rng.normal(size=(30, 8))
    pairs = pd.DataFrame({"entity1": ["G0"], "entity2": ["G1"]})
    r = recall(g, p, pairs)
    assert r["n_pairs"] == 1 and r[f"recall_{THRS[0][0]}_{THRS[0][1]}"] is None
