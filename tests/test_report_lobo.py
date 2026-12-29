"""Leave-one-batch-out report on synthetic results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import report_lobo as RL  # noqa: E402

UNITS = [f"p{i}" for i in range(40)]


def write_run(root: Path, method: str, fold: str, seed: int, r10: float, mp: float,
              fold_name: str | None = None, override: dict | None = None) -> None:
    d = root / RL.run_rel(method, fold, seed)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash((method, fold, seed))) % 2**32)
    rows, agg = [], {}
    for stage, base_r, base_m in (("post_harmony", r10, mp), ("pre_harmony", r10 - 0.05, mp - 0.02)):
        v = rng.normal(0, 0.02, len(UNITS))
        v -= v.mean()
        w = rng.normal(0, 0.01, len(UNITS))
        w -= w.mean()
        for u, a, b in zip(UNITS, base_r + v, base_m + w):
            rows.append({"stage": stage, "label": u, "R@10": a, "mean_average_precision": b})
        agg[stage] = {"recall": {"R@10": float(np.mean(base_r + v))},
                      "replicate_map": {"mAP": float(np.mean(base_m + w))}}
    pd.DataFrame(rows).to_csv(d / "per_perturbation.csv", index=False)
    (d / "metrics.json").write_text(json.dumps({
        "protocol": "P-strict", "fold": fold_name or RL.fold_batch(fold), "seed": seed, "dataset": "rxrx1",
        "eval_split": "heldout", "alpha": 1.0, "component": "cn", "input_view": "C", "git_hash": "deadbeef",
        "config_path": f"configs/E7lobo/{method}_f{fold}_rxrx1_seed{seed}.yaml",
        "postprocess": {"pca_dim": None}, "metrics": agg}), encoding="utf-8")
    ov = {"val_batch": RL.VAL_BATCH, "heldout_batch": RL.fold_batch(fold), "exclude_sources": RL.EXCLUDE}
    ov.update(override or {})
    (d / "config.yaml").write_text(
        "dataset: rxrx1\nprotocol: P-strict\nview: C\nmodel: {}\n"
        f"split_override:\n  val_batch: {ov['val_batch']}\n  heldout_batch: {ov['heldout_batch']}\n"
        f"  exclude_sources: [{', '.join(ov['exclude_sources'])}]\n", encoding="utf-8")


def make_fold(root: Path, fold: str, r10: dict[str, float], mp: float = 0.9, **kw) -> None:
    for m in RL.METHODS:
        for s in RL.SEEDS:
            write_run(root, m, fold, s, r10[m] + 0.002 * s, mp, **kw)


def test_fold_stats_point_diff_and_ci(tmp_path):
    make_fold(tmp_path, "02", {"pvil11": 0.50, "a1_c": 0.45, "c2": 0.47})
    runs = RL.load_fold("02", tmp_path)
    res = RL.fold_stats(runs, "02", n_boot=200, rng_seed=0, ci=0.95)
    post = res["stages"]["post_harmony"]
    assert res["fold"] == "HEPG2-02"
    assert post["methods"]["pvil11"]["r10"]["mean"] == pytest.approx(0.502, abs=1e-6)
    assert len(post["methods"]["pvil11"]["r10"]["seeds"]) == 3
    d = post["diff"]["pvil11-a1_c"]["r10"]
    assert d["diff"] == pytest.approx(0.05, abs=1e-6)
    assert d["ci"][0] < d["diff"] < d["ci"][1]
    assert post["diff"]["pvil11-c2"]["r10"]["diff"] == pytest.approx(0.03, abs=1e-6)
    assert post["n_units"]["r10"] == len(UNITS)
    assert res["stages"]["pre_harmony"]["methods"]["pvil11"]["r10"]["mean"] == pytest.approx(0.452, abs=1e-6)
    again = RL.fold_stats(runs, "02", n_boot=200, rng_seed=0, ci=0.95)
    assert again["stages"]["post_harmony"]["diff"]["pvil11-a1_c"]["r10"]["ci"] == d["ci"]


def test_sign_summary_counts_folds_not_pooled(tmp_path):
    make_fold(tmp_path, "02", {"pvil11": 0.50, "a1_c": 0.45, "c2": 0.47})
    make_fold(tmp_path, "03", {"pvil11": 0.40, "a1_c": 0.42, "c2": 0.39})
    folds = [RL.fold_stats(RL.load_fold(f, tmp_path), f, 200, 0, 0.95) for f in ("02", "03")]
    s = RL.sign_summary(folds)["pvil11-a1_c"]
    assert (s["n_folds"], s["n_positive"], s["n_negative"]) == (2, 1, 1)
    assert s["n_ci_above_zero"] == 1 and s["n_ci_below_zero"] == 1
    assert s["diffs"][0] == pytest.approx(0.05, abs=1e-6) and s["diffs"][1] == pytest.approx(-0.02, abs=1e-6)


def test_missing_fold_is_reported_not_guessed(tmp_path):
    make_fold(tmp_path, "02", {"pvil11": 0.50, "a1_c": 0.45, "c2": 0.47})
    assert RL.load_fold("03", tmp_path) is None
    assert RL.load_fold("02", tmp_path) is not None


def test_rejects_wrong_fold_or_override(tmp_path):
    make_fold(tmp_path, "02", {"pvil11": 0.5, "a1_c": 0.45, "c2": 0.47}, fold_name="HEPG2-09")
    with pytest.raises(SystemExit, match="fold"):
        RL.load_fold("02", tmp_path)
    make_fold(tmp_path, "03", {"pvil11": 0.5, "a1_c": 0.45, "c2": 0.47},
              override={"exclude_sources": ["HEPG2-05"]})
    with pytest.raises(SystemExit, match="split_override"):
        RL.load_fold("03", tmp_path)


def test_summary_md_has_no_verdict_language(tmp_path):
    make_fold(tmp_path, "02", {"pvil11": 0.50, "a1_c": 0.45, "c2": 0.47})
    folds = [RL.fold_stats(RL.load_fold("02", tmp_path), "02", 200, 0, 0.95)]
    res = {"rule": RL.RULE, "dataset": "rxrx1", "folds": folds, "missing_folds": ["03", "04"],
           "sign": RL.sign_summary(folds),
           "config": {"n_boot": 200, "rng_seed": 0, "ci": 0.95}}
    md = "\n".join(RL.summary_md(res))
    assert "reported only" in md and "HEPG2-02" in md
    assert "Unfinished folds" in md and "HEPG2-03" in md
    body = "\n".join(l for l in md.splitlines() if l.startswith("|"))
    for word in ("superior", "met |", "passed", "supported"):
        assert word not in body
