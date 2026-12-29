"""Three-seed judging rules."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("judge_e1", REPO / "scripts/judge_e1.py")
J = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J)

CFG_PATH = "configs/judge/E1_3seed.yaml"
DELTA_BIO_REGISTERED = 0.010


def test_paired_units_seed_resampling_and_invariance():
    rng = np.random.default_rng(1)
    v = rng.random(50)
    base = np.tile(v, (3, 1))
    pv = base + 0.05
    b = J.hier_boot({"P": pv, "B": base}, 200, [0, 1, 0])
    assert np.allclose(b["P"] - b["B"], 0.05, atol=1e-12)
    w = rng.random((3, 50))
    assert J.point(w) == pytest.approx(float(w.mean(axis=1).mean()), abs=1e-12)
    off = np.array([[0.0], [0.1], [0.2]]) + np.zeros((3, 50))
    s1 = J.hier_boot({"P": off}, 300, [0, 1, 0])["P"]
    s0 = J.hier_boot({"P": off}, 300, [0, 1, 0], resample_seeds=False)["P"]
    assert s1.std() > 0.01 and np.allclose(s0, 0.1)
    assert set(np.round(s1, 6)) <= {round(k / 30, 6) for k in range(7)}
    b2 = J.hier_boot({"P": pv, "B": base, "C": rng.random((3, 50))}, 200, [0, 1, 0])
    assert np.array_equal(b2["P"], b["P"]) and np.array_equal(b2["B"], b["B"])
    assert np.array_equal(J.hier_boot({"P": pv, "B": base}, 200, [0, 1, 0])["P"], b["P"])
    m = J.hier_boot({"P": base}, 100, [0, 1, 2], stat="median", resample_seeds=False)["P"]
    assert J.point(base, "median") == pytest.approx(float(np.median(v)))
    assert m.min() >= v.min() and m.max() <= v.max() and len(set(np.round(m, 12))) > 1


def test_ci_and_upper_definitions():
    boot = {"P": np.linspace(0.0, 1.0, 101), "B": np.zeros(101)}
    pt = {"P": 0.5, "B": 0.0}
    c = J.sup_ci(boot, pt, "P", "B", 0.95)
    assert c["diff"] == 0.5 and c["ci"][0] == pytest.approx(0.025) and c["ci"][1] == pytest.approx(0.975)
    n = J.ni_upper(boot, pt, "B", "P", 0.95)
    assert n["diff"] == -0.5 and n["upper"] == pytest.approx(-0.05)


def _cfg(bio=0.010):
    cfg = J.load_config(CFG_PATH)
    cfg["delta"]["scib_bio"] = bio
    return cfg


def _ev(cfg, lo=0.01, ni_up=0.0, ni_map=0.0, ni_cp=0.0, bio=0.0, points=None, missing=()):
    ev = {}
    for ds in cfg["datasets"]:
        pts = {m: (None if m in missing else 0.3) for m in cfg["runs"][ds]}
        pts[cfg["pvil"]] = 0.35
        pts["B2"] = None if "B2" in missing else 0.32
        if points:
            pts.update(points.get(ds, {}))
        comps = [m for m in cfg["runs"][ds] if m != cfg["pvil"] and m not in missing]
        ev[ds] = {"points": pts,
                  "sup": {m: {"diff": 0.02, "ci": [lo, lo + 0.04]} for m in comps},
                  "ni_r10": {m: {"diff": -0.02, "upper": ni_up} for m in comps},
                  "ni_map": {m: {"diff": -0.01, "upper": ni_map} for m in comps},
                  "ni_cp": {m: {"diff": 0.0, "upper": ni_cp} for m in comps},
                  "bio": {"diff": bio}}
    return ev


def test_all_pass_and_strict_bounds():
    cfg = _cfg()
    v = J.decide(_ev(cfg), cfg)
    assert v["H2"]["label"] == "supported" and v["second_claim"]["label"] == "supported" and v["goal"]["label"] == "met"
    assert v["datasets"]["rxrx1"]["strongest"] == "B2" and v["datasets"]["jump_cp"]["second_claim"]["kind"] == "non-inferiority"
    ev = _ev(cfg)
    ev["rxrx1"]["sup"]["A1-C"]["ci"][0] = 0.0
    v = J.decide(ev, cfg)
    assert v["H2"]["label"] == "not supported" and v["second_claim"]["label"] == "not supported"
    assert v["datasets"]["rxrx1"]["sota_strongest"] == "A1-C" and v["goal"]["sota_ok"] is False
    ev = _ev(cfg, ni_up=cfg["delta"]["r10"])
    v = J.decide(ev, cfg)
    assert v["second_claim"]["label"] == "not supported" and v["H2"]["label"] == "supported"
    v = J.decide(_ev(cfg, ni_map=cfg["delta"]["map"]), cfg)
    assert v["goal"]["label"] == "not met" and v["goal"]["noninferiority_ok"] is False


def test_strongest_includes_c1_c2_and_sota():
    cfg = _cfg()
    ev = _ev(cfg, points={"jump_cp": {"C2": 0.33}})
    ev["jump_cp"]["sup"]["C2"]["ci"][0] = -0.001
    v = J.decide(ev, cfg)
    assert v["datasets"]["jump_cp"]["strongest"] == "C2" and v["H2"]["label"] == "not supported"
    assert J.pick_strongest({"B2": 0.3, "B4": 0.3, "C1": 0.1, "C2": 0.3}, ["B2", "B4", "C1", "C2"]) == "B2"
    ev = _ev(cfg, points={"rxrx1": {"SubCell-C": 0.34}})
    ev["rxrx1"]["sup"]["SubCell-C"]["ci"][0] = -0.01
    v = J.decide(ev, cfg)
    assert v["datasets"]["rxrx1"]["sota_strongest"] == "SubCell-C"
    assert v["goal"]["label"] == "not met" and v["H2"]["label"] == "supported"


def test_missing_and_excluded():
    cfg = _cfg()
    ev = _ev(cfg, missing=("B4",))
    ev["rxrx1"]["sup"]["A1-C"]["ci"][0] = -0.05
    v = J.decide(ev, cfg)
    assert v["H2"]["label"] == "incomplete" and v["second_claim"]["label"] == "incomplete"
    assert v["datasets"]["rxrx1"]["h2"]["vs_control"] is False and v["datasets"]["rxrx1"]["strongest"] is None
    v = J.decide(_ev(cfg, missing=("SubCell-C",)), cfg)
    assert v["goal"]["label"] == "incomplete" and v["H2"]["label"] == "supported"
    ev = _ev(cfg)
    ev["rxrx1"]["ni_cp"]["A1-C"]["upper"] = 0.5
    v = J.decide(ev, cfg)
    assert "cp_r" not in v["datasets"]["rxrx1"]["goal"]["noninferiority"] and v["goal"]["label"] == "met"
    ev["jump_cp"]["ni_cp"]["A1-C"]["upper"] = cfg["delta"]["cp_r"]
    assert J.decide(ev, cfg)["goal"]["label"] == "not met"
    cfg0 = _cfg(bio=None)
    assert J.decide(_ev(cfg0), cfg0)["goal"]["label"] == "incomplete"
    assert J.decide(_ev(cfg, bio=None), cfg)["goal"]["label"] == "incomplete"
    assert J.decide(_ev(cfg, bio=cfg["delta"]["scib_bio"]), cfg)["goal"]["label"] == "not met"


def test_config_matches_registration():
    cfg = J.load_config(CFG_PATH)
    assert cfg["datasets"] == ["rxrx1", "jump_cp"] and cfg["seeds"] == [0, 1, 2]
    assert cfg["pvil"] == "pvil11" and cfg["control"] == "A1-C"
    assert cfg["strongest_pool"] == ["B2", "B4", "C1", "C2"]
    assert cfg["sota_pool"] == ["A1-C", "OpenPhenom-C", "SubCell-C"]
    assert cfg["holm_family"] == ["A1-C", "B2", "B4", "C1", "C2", "OpenPhenom-C", "SubCell-C"]
    assert cfg["second_claim"] == {"superiority": ["rxrx1"], "noninferiority": ["jump_cp"]}
    assert cfg["jump_val_metric"] == "target2"
    assert cfg["bootstrap"] == {"n_boot": 1000, "rng_seed": 0, "ci": 0.95, "one_sided": 0.95}
    d = dict(cfg["delta"])
    assert d.pop("scib_bio") == DELTA_BIO_REGISTERED
    assert d == {"r10": 0.016, "map": 0.010, "cp_r": 0.014}
    assert cfg["cp_r_judged"] == {"rxrx1": False, "jump_cp": True}
    for ds in cfg["datasets"]:
        assert set(cfg["runs"][ds]) == {"pvil11", "A1-C", "B2", "B4", "C1", "C2", "OpenPhenom-C", "SubCell-C"}
        for m, p in cfg["runs"][ds].items():
            assert p is None or (len(p) == 3 and all(f"/{ds}/seed{k}" in x for k, x in enumerate(p)))


_REAL = all((REPO / "results" / p / "metrics_val.json").exists()
            for p in ("HP3/pvil11_t3/rxrx1/seed0", "E1v11/pvil11/rxrx1/seed1", "E1v11/pvil11/rxrx1/seed2",
                      "HP3/pvil11_t2/jump_cp/seed0", "E1v11/pvil11/jump_cp/seed1", "E1v11/pvil11/jump_cp/seed2"))


@pytest.mark.skipif(not _REAL, reason="stored pvil11 results not available")
def test_real_val_reproduces_table():
    cfg = J.load_config(CFG_PATH)
    cfg["bootstrap"]["n_boot"] = 200
    t2 = J._load_module("diag_jump_target2").target2_flags()
    ev, rep = J.evidence(copy.deepcopy(cfg), "val", t2)
    t = {ds: rep[ds]["table"] for ds in cfg["datasets"]}
    assert t["jump_cp"]["pvil11"]["r10"]["mean"] == pytest.approx(0.2918, abs=1e-4)
    assert t["jump_cp"]["pvil11"]["r10"]["sd"] == pytest.approx(0.0093, abs=1e-4)
    assert t["jump_cp"]["B2"]["r10"]["mean"] == pytest.approx(0.2844, abs=1e-4)
    assert t["jump_cp"]["pvil11"]["r10_all"]["mean"] == pytest.approx(0.1609, abs=1e-4)
    assert t["jump_cp"]["A1-C"]["map"]["mean"] == pytest.approx(0.1285, abs=1e-4)
    assert t["rxrx1"]["C2"]["r10"]["mean"] == pytest.approx(0.4937, abs=1e-4)
    assert rep["jump_cp"]["n_units"]["r10"] == 289
    assert ev["jump_cp"]["sup"]["B2"]["diff"] == pytest.approx(0.0074, abs=1e-4)
    assert ev["jump_cp"]["sup"]["C2"]["diff"] == pytest.approx(-0.0003, abs=1e-4)
    assert t["rxrx1"]["pvil11"]["r10"]["mean"] == pytest.approx(0.5539, abs=1e-4)
    assert t["rxrx1"]["pvil11"]["r10"]["sd"] == pytest.approx(0.0010, abs=1e-4)
    assert ev["rxrx1"]["sup"]["A1-C"]["diff"] == pytest.approx(0.1380, abs=1e-4)
    assert ev["rxrx1"]["sup"]["C2"]["diff"] == pytest.approx(0.0603, abs=1e-4)
    v = J.decide(ev, cfg)
    assert (v["H2"]["label"], v["second_claim"]["label"], v["goal"]["label"]) == ("not supported", "supported", "not met")
    ev2, _ = J.evidence(copy.deepcopy(cfg), "val", t2)
    assert ev2 == ev


CFG3_PATH = "configs/judge/E1_3seed_3ds.yaml"


def test_three_dataset_config_matches_registration():
    c2, c3 = J.load_config(CFG_PATH), J.load_config(CFG3_PATH)
    assert c3["datasets"] == ["rxrx1", "jump_cp", "rxrx3_core"]
    for k in ("seeds", "pvil", "control", "strongest_pool", "sota_pool", "holm_family", "jump_val_metric", "bootstrap", "delta"):
        assert c3[k] == c2[k], k
    for ds in ("rxrx1", "jump_cp"):
        assert c3["runs"][ds] == c2["runs"][ds] and c3["reference"][ds] == c2["reference"][ds]
        assert c3["cp_r_judged"][ds] == c2["cp_r_judged"][ds]
    assert c3["second_claim"] == {"superiority": ["rxrx1", "rxrx3_core"], "noninferiority": ["jump_cp"]}
    assert c3["cp_r_judged"]["rxrx3_core"] is True
    r3 = c3["runs"]["rxrx3_core"]
    assert set(r3) == {"pvil11", "A1-C", "B2", "B4", "C1", "C2", "OpenPhenom-C", "SubCell-C"}
    for m, p in r3.items():
        if m == "pvil11" and p is None:
            continue
        assert len(p) == 3 and all(x.endswith(f"/rxrx3_core/seed{k}") for k, x in enumerate(p)), m
    assert r3["A1-C"][0] == "E1/a1_c/rxrx3_core/seed0" and r3["B4"][0] == "E1/b4/rxrx3_core/seed0"
    assert set(c3["reference"]["rxrx3_core"]) == {"OpenPhenom-frozen", "SubCell-frozen"}
    assert (REPO / CFG3_PATH).read_text().count("HP3_RXRX3_PLACEHOLDER") == (1 if r3["pvil11"] is None else 0)


def test_three_dataset_conjunction():
    cfg = J.load_config(CFG3_PATH)
    cfg["runs"]["rxrx3_core"]["pvil11"] = ["x/rxrx3_core/seed0", "x/rxrx3_core/seed1", "x/rxrx3_core/seed2"]
    v = J.decide(_ev(cfg), cfg)
    assert v["H2"]["label"] == "supported" and v["second_claim"]["label"] == "supported" and v["goal"]["label"] == "met"
    assert v["datasets"]["rxrx3_core"]["second_claim"]["kind"] == "superiority"
    assert set(v["datasets"]["rxrx3_core"]["goal"]["noninferiority"]) == {"map", "cp_r", "scib_bio"}
    ev = _ev(cfg)
    ev["rxrx3_core"]["sup"]["A1-C"]["ci"][0] = -0.01
    v = J.decide(ev, cfg)
    assert v["H2"]["label"] == "not supported" and v["second_claim"]["label"] == "not supported"
    assert v["goal"]["label"] == "not met" and v["datasets"]["rxrx1"]["h2"]["ok"] is True
    ev = _ev(cfg)
    ev["rxrx3_core"]["ni_cp"]["A1-C"]["upper"] = cfg["delta"]["cp_r"]
    assert J.decide(ev, cfg)["goal"]["label"] == "not met"
    v = J.decide(_ev(cfg, missing=("B2",)), cfg)
    assert v["H2"]["label"] == "incomplete"
