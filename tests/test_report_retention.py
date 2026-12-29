"""Retention report. No test-batch data are read."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import judge_e1 as J  # noqa: E402
import report_retention as R  # noqa: E402
from pvil.eval import heldout as H  # noqa: E402

H3 = yaml.safe_load((REPO / "configs/judge/H3_retention.yaml").read_text())
DS_NAME = {"RxRx1": "rxrx1", "RxRx3-core": "rxrx3_core", "JUMP-CP": "jump_cp"}


def _p0_r10() -> dict:
    text = (REPO / "docs/benchmark_reference_values.md").read_text()
    block = text.split("**Cross-batch R@10**", 1)[1].split("**Replicate mAP**", 1)[0]
    out = {}
    for line in block.splitlines():
        m = re.match(r"\|\s*(RxRx1|RxRx3-core|JUMP-CP)\s*\|\s*(\w+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
        if m:
            out.setdefault(DS_NAME[m[1]], {})[m[2]] = dict(zip(("C", "CD", "S", "SD"), map(float, m.groups()[2:])))
    return out


def test_criterion1_values_match_p0_table():
    p0 = _p0_r10()
    for ds, tab in H3["criterion1"]["r10"].items():
        assert set(tab) == set(p0[ds]) == {"SubCell", "DINO", "OpenPhenom"}
        for enc, v in tab.items():
            assert (v["S"], v["C"]) == (p0[ds][enc]["S"], p0[ds][enc]["C"])
    got = {ds: R.criterion1(H3, ds) for ds in H3["criterion1"]["r10"]}
    assert got["rxrx1"]["backbone"] == "SubCell" and got["rxrx1"]["value"] == pytest.approx(0.409 / 0.676)
    assert got["jump_cp"]["backbone"] == "SubCell" and got["jump_cp"]["value"] == pytest.approx(0.140 / 0.170)
    assert got["rxrx3_core"]["backbone"] == "DINO" and got["rxrx3_core"]["value"] == pytest.approx(0.123 / 0.296)


def test_metric_ids_do_not_overlap_judge():
    used = set(J.METRIC_ID.values()) | {10}
    assert not used & set(H3["metric_id"].values())
    assert set(H3["metric_id"]) == {f"rho_{k}_{v}" for k in ("a", "w") for v in H3["report_views"]}


def test_ratio_boot_identity_and_rng_rule():
    rng = np.random.default_rng(0)
    X = {"pvil11": rng.uniform(0.1, 0.9, (3, 40)), "A1-C": rng.uniform(0.1, 0.9, (3, 40))}
    same = R.ratio_boot(X, X, 50, [0, 1, 20])
    assert all(np.array_equal(v, np.ones(50)) for v in same.values())
    ones = {m: np.ones_like(A) for m, A in X.items()}
    hb = J.hier_boot(X, 50, [0, 1, 20])
    rb = R.ratio_boot(X, ones, 50, [0, 1, 20])
    for m in X:
        assert rb[m] == pytest.approx(hb[m], abs=1e-12)
    assert np.allclose(R.seed_ratios(2 * X["A1-C"], X["A1-C"]), 2.0)


def test_judge_dataset_and_h3_labels():
    boot = {"pvil11": np.full(100, 0.70), "A1-C": np.full(100, 0.50)}
    pt = {"pvil11": 0.70, "A1-C": 0.50}
    ok = R.judge_dataset(pt, boot, "pvil11", "A1-C", 0.60, 0.95)
    assert ok["met"] is True and ok["vs_criterion1"] and ok["vs_control"]["diff"] == pytest.approx(0.2)
    assert R.judge_dataset(pt, boot, "pvil11", "A1-C", 0.75, 0.95)["met"] is False
    worse = {"pvil11": np.full(100, 0.70), "A1-C": np.full(100, 0.80)}
    assert R.judge_dataset({"pvil11": 0.7, "A1-C": 0.8}, worse, "pvil11", "A1-C", 0.6, 0.95)["met"] is False
    assert R.judge_dataset({"pvil11": 0.7}, boot, "pvil11", "A1-C", 0.6, 0.95)["met"] is None
    assert R.decide_h3({"a": True, "b": True})["label"] == "supported"
    assert R.decide_h3({"a": True, "b": False})["label"] == "not supported"
    assert R.decide_h3({"a": True, "b": None})["label"] == "incomplete"


_SRC = REPO / "results/E1/a1_c/rxrx1/seed0"


@pytest.mark.skipif(not (_SRC / "metrics_val.json").exists(), reason="stored A1-C RxRx1 result not available")
def test_load_view_run_checks(tmp_path):
    rel = "E1/a1_c/rxrx1/seed0"
    dst = tmp_path / rel
    dst.mkdir(parents=True)
    m = json.loads((_SRC / "metrics_val.json").read_text())
    shutil.copy(_SRC / "per_perturbation_val.csv", dst / "per_perturbation_val_inS.csv")
    m["input_view"] = "S"
    (dst / "metrics_val_inS.json").write_text(json.dumps(m))
    r = R.load_view_run(rel, "rxrx1", 0, "val", "S", root=tmp_path)
    assert r["post_harmony"]["r10"].mean() == pytest.approx(m["metrics"]["post_harmony"]["recall"]["R@10"], abs=1e-12)
    assert R.load_view_run(rel, "rxrx1", 0, "val", "N", root=tmp_path) is None
    for key, val in (("input_view", "N"), ("postprocess", {"pca_dim": 50}), ("eval_split", "heldout")):
        bad = dict(m, **{key: val})
        (dst / "metrics_val_inS.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            R.load_view_run(rel, "rxrx1", 0, "val", "S", root=tmp_path)


def test_inview_list_is_consistent():
    lst = REPO / "configs/judge/test_open_E1b_inview.list"
    items = [x.split() for x in H.read_list(lst)]
    assert len(items) == 144 and {v for _, v in items} == {"S", "N"}
    cfgs = {c for c, _ in items}
    assert len(cfgs) == 72 and all((REPO / c).is_file() for c in cfgs)
    first = set(H.read_list(REPO / "configs/judge/test_open_E1.list"))
    judged = {c for c in first if "frozen" not in c}
    assert all([c, v] in items for c in judged for v in ("S", "N"))
    assert all("rxrx3_core" in c for c in cfgs - first)


_E2E = {m: J.load_config("configs/judge/E1_3seed_3ds.yaml")["runs"]["rxrx1"][m] for m in ("pvil11", "A1-C")}


@pytest.mark.skipif(not all((REPO / "results" / d / "metrics_val.json").exists() for ds in _E2E.values() for d in ds),
                    reason="stored RxRx1 results not available")
def test_evidence_end_to_end(tmp_path):
    import pandas as pd
    for m, dirs in _E2E.items():
        f = 1.0 if m == "pvil11" else 0.5
        for d in dirs:
            src, dst = REPO / "results" / d, tmp_path / d
            dst.mkdir(parents=True)
            for name in ("metrics_val.json", "per_perturbation_val.csv"):
                shutil.copy(src / name, dst / name)
            pp = pd.read_csv(src / "per_perturbation_val.csv")
            pp["R@10"] *= f
            pp["mean_average_precision"] *= f
            pp.to_csv(dst / "per_perturbation_val_inS.csv", index=False)
            mj = json.loads((src / "metrics_val.json").read_text())
            mj["input_view"] = "S"
            for st in ("pre_harmony", "post_harmony"):
                mj["metrics"][st]["recall"]["R@10"] *= f
                mj["metrics"][st]["replicate_map"]["mAP"] *= f
            (dst / "metrics_val_inS.json").write_text(json.dumps(mj))
    h3 = dict(H3, report_views=["S"])
    jc = J.load_config(H3["judge_config"])
    jc["datasets"] = ["rxrx1"]
    ev, rep = R.evidence(h3, jc, "val", None, root=tmp_path)
    e = ev["rxrx1"]
    assert e["pvil"]["rho_a"] == pytest.approx(1.0) and e["pvil"]["ci"] == pytest.approx([1.0, 1.0])
    assert e["criterion2"] == pytest.approx(0.5) and e["vs_control"]["ci"][0] == pytest.approx(0.5)
    assert e["met"] is True and R.decide_h3({"rxrx1": e["met"]})["label"] == "supported"
    t = rep["rxrx1"]["table"]["S"]["post_harmony"]["A1-C"]
    assert t["rho_w"]["mean"] == pytest.approx(0.5) and t["r10_S"]["mean"] == pytest.approx(0.5 * t["r10_C"]["mean"])
    assert set(rep["rxrx1"]["delta"]["S"]) == {"A1-C"} and rep["rxrx1"]["missing"]["S"] == ["B2", "B4", "C1", "C2", "OpenPhenom-C", "SubCell-C"]
