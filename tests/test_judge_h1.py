"""Judging rules of the view decomposition."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    sys.path.insert(0, str(REPO / "scripts"))
    sys.path.insert(0, str(REPO / "src"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load("judge_h1")


def _run(dirname: str, r10: dict[str, float], mp: dict[str, float]) -> dict:
    labels = list(r10)
    return {"dir": dirname,
            H.STAGE: {"r10": pd.Series([r10[k] for k in labels], index=labels),
                      "map": pd.Series([mp[k] for k in labels], index=labels)}}


def _by_view(vals: dict[str, list[list[float]]]) -> dict[str, list]:
    out = {}
    for v, seeds in vals.items():
        out[v] = [_run(f"{v}/seed{i}", {f"p{j}": x for j, x in enumerate(s)},
                       {f"p{j}": x / 2 for j, x in enumerate(s)}) for i, s in enumerate(seeds)]
    return out


def test_arrays_shape_and_order():
    X = H.arrays(_by_view({"N": [[0.4, 0.6], [0.5, 0.7]], "S": [[0.1, 0.3], [0.2, 0.2]]}), "r10")
    assert set(X) == {"N", "S"}
    assert X["N"].shape == (2, 2)
    np.testing.assert_allclose(X["N"], [[0.4, 0.6], [0.5, 0.7]])


def test_arrays_skips_missing_view():
    by = _by_view({"N": [[0.4, 0.6]]})
    by["S"] = None
    assert set(H.arrays(by, "r10")) == {"N"}


def test_arrays_rejects_different_perturbations():
    by = _by_view({"N": [[0.4, 0.6]], "S": [[0.1, 0.3]]})
    by["S"][0][H.STAGE]["r10"].index = ["p0", "zz"]
    with pytest.raises(SystemExit):
        H.arrays(by, "r10")


def test_paired_boot_uses_same_draw_for_every_view():
    A = np.array([[0.1, 0.5, 0.9], [0.2, 0.4, 0.8]])
    boot = H.paired_boot({"N": A, "S": A.copy()}, n_boot=50, entropy=[0, 1, 30])
    np.testing.assert_allclose(boot["N"], boot["S"])


def test_paired_boot_is_deterministic_and_rejects_ragged_input():
    X = {"N": np.array([[0.4, 0.6]]), "S": np.array([[0.1, 0.3]])}
    a = H.paired_boot(X, 20, [0, 1, 30])["N"]
    b = H.paired_boot(X, 20, [0, 1, 30])["N"]
    np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError):
        H.paired_boot({"N": np.zeros((2, 3)), "S": np.zeros((2, 4))}, 5, [0, 1, 30])


def test_gap_point_and_ci():
    X = {"N": np.array([[0.5, 0.7]]), "S": np.array([[0.1, 0.3]])}
    boot = H.paired_boot(X, 200, [0, 1, 30])
    g = H.gap(X, boot, "N", "S", 0.95)
    assert g["diff"] == pytest.approx(0.4)
    assert g["met"] is True and g["ci"][0] > 0
    same = {"N": X["N"], "S": X["N"].copy()}
    g0 = H.gap(same, H.paired_boot(same, 200, [0, 1, 30]), "N", "S", 0.95)
    assert g0["diff"] == pytest.approx(0.0) and g0["met"] is False


def test_density_recovery():
    X = {"C": np.array([[0.5]]), "S": np.array([[0.1]]), "SD": np.array([[0.2]])}
    assert H.density_recovery(X) == pytest.approx(0.25)
    assert H.density_recovery({"C": np.array([[0.1]]), "S": np.array([[0.1]]), "SD": np.array([[0.2]])}) is None
    assert H.density_recovery({"C": np.array([[0.5]])}) is None


def test_decide_rule_two_of_three():
    mk = lambda met: {"judged": {"met": met}}  # noqa: E731
    v = H.decide({"a": mk(True), "b": mk(True), "c": mk(False)}, 2)
    assert v["value"] is True and v["label"] == "supported" and v["n_met"] == 2
    assert v["datasets"] == {"a": "met", "b": "met", "c": "not met"}
    v2 = H.decide({"a": mk(True), "b": mk(False), "c": mk(False)}, 2)
    assert v2["value"] is False and v2["label"] == "not supported"


def test_decide_ignores_datasets_without_results():
    v = H.decide({"a": {"judged": {"met": True}}, "b": {"missing": ["S"]}}, 2)
    assert v["value"] is False and set(v["datasets"]) == {"a"}


def test_config_is_val_only_and_ids_do_not_collide():
    import judge_e1 as J

    cfg = J.load_config("configs/judge/H1_views.yaml")
    assert cfg["train_view"] == "N" and cfg["judged"] == {"metric": "r10", "high": "N", "low": "S"}
    assert cfg["rule"]["datasets_required"] == 2
    assert set(cfg["metric_id"].values()).isdisjoint({0, 1, 2, 3, 10, 20, 21, 22, 23})
    assert all(p.startswith("E2/a1_n/") for ps in cfg["runs"].values() for p in ps)
