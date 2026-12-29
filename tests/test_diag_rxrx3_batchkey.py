"""RxRx3-core batch-key diagnostic on a synthetic well table."""

import argparse
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("diag_rxrx3_batchkey", REPO / "scripts/diag_rxrx3_batchkey.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

GENES = {"e0": [0, 1, 2, 3], "e1": [0, 1, 2, 3], "e2": [4, 5, 6, 7], "e3": [4, 5, 6, 7], "e4": [0, 4, 8, 9], "e5": [0, 4, 8, 9]}


def _meta() -> pd.DataFrame:
    rows = []
    for e, genes in GENES.items():
        for p in (1, 2, 3):
            for g in genes:
                rows += [{"plate_key": f"{e}_{p}", "source": str(p), "label": f"g{g}", "role": "treatment",
                          "is_heldout_batch": p == 3}] * 2
            rows.append({"plate_key": f"{e}_{p}", "source": str(p), "label": "EMPTY", "role": "control", "is_heldout_batch": p == 3})
    return pd.DataFrame(rows)


def _onehot(codes, noise=1e-3, seed=0):
    codes = pd.Categorical(codes).codes
    return np.eye(codes.max() + 1)[codes] + noise * np.random.default_rng(seed).standard_normal((len(codes), codes.max() + 1))


def test_same_experiment_only_embedding():
    meta = _meta()
    X = _onehot(D.experiment_of(meta))
    r, per = D.noexp_scores({"X_pca": X, "X_pca_harmony": X}, meta, None, "exp")
    assert r["post_R@10_std"] > 0.9
    assert r["post_first_hit_same_exp"] == 1.0
    assert r["post_R@10_no_same_exp"] < r["post_R@10_std"] - 0.3
    assert r["n_query"] == 6 * 4 * 2 and r["n_query_cross_exp"] == r["n_query"]
    assert set(per.stage) == {"pre_harmony", "post_harmony"} and per.label.nunique() == 10
    assert np.isclose(per.query("stage == 'post_harmony'")["R@10_no_same_exp"].mean(), r["post_R@10_no_same_exp"])
    G = _onehot(meta.label.to_numpy(), seed=1)
    rg, _ = D.noexp_scores({"X_pca": G, "X_pca_harmony": G}, meta, None, "gene")
    assert rg["post_R@10_no_same_exp"] == 1.0 and rg["post_R@10_std"] == 1.0


def test_nulls_and_reference_check():
    meta = _meta()
    nl = D.nulls(meta)
    assert nl["n_experiments"] == 6 and nl["twin_group_sizes"] == {2: 3}
    assert nl["exp_id_R@10"][0] > 0.9 and nl["twin_id_R@10_no_same_exp"][0] > 0.9
    assert 0.0 <= nl["random_R@10"] <= 1.0
    X = _onehot(D.experiment_of(meta))
    r, _ = D.noexp_scores({"X_pca": X, "X_pca_harmony": X}, meta, None, "exp")
    ok = {f"{st}_harmony": {"recall": {"R@10": r[f"{st}_R@10_std"]}} for st in ("pre", "post")}
    D.noexp_scores({"X_pca": X, "X_pca_harmony": X}, meta, ok, "exp")
    bad = copy.deepcopy(ok)
    bad["post_harmony"]["recall"]["R@10"] += 0.01
    with pytest.raises(SystemExit):
        D.noexp_scores({"X_pca": X, "X_pca_harmony": X}, meta, bad, "exp")


def test_guard_placeholder_and_runs(monkeypatch, tmp_path):
    monkeypatch.delenv("PVIL_OPEN_TEST", raising=False)
    a = argparse.Namespace(config="configs/judge/E1_3seed_3ds.yaml", split="heldout", out=str(tmp_path / "o"), runs=None)
    with pytest.raises(SystemExit, match="PVIL_OPEN_TEST"):
        D.config_mode(a)
    assert not (tmp_path / "o").exists()
    J = D._judge()
    cfg = J.load_config("configs/judge/E1_3seed_3ds.yaml")
    cfg["runs"]["rxrx3_core"]["pvil11"] = None
    with pytest.raises(SystemExit, match="no run path"):
        D.run_list(cfg, None)
    cfg["runs"]["rxrx3_core"]["pvil11"] = [f"x/pvil11/rxrx3_core/seed{k}" for k in (0, 1, 2)]
    rl = D.run_list(cfg, None)
    assert len(rl) == 8 * 3 + 2 and sum(not r["judged"] for r in rl) == 2
    assert {r["seed"] for r in rl if r["judged"]} == {0, 1, 2}
    rl = D.run_list(cfg, "B4=E1/b4/rxrx3_core/seed1")
    assert rl == [{"name": "B4 s1", "method": "B4", "seed": 1, "rel": "E1/b4/rxrx3_core/seed1", "judged": True}]
