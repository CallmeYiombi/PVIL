import numpy as np
import pandas as pd

from pvil.eval.metrics import replicate_map


def _meta():
    rows = []
    for b in ("b1", "b2"):
        for p in ("p1", "p2"):
            for lab in ("A", "B"):
                rows.append((lab, "perturbation", f"{b}_{p}", b))
            rows.append(("__control__", "control", f"{b}_{p}", b))
    m = pd.DataFrame(rows, columns=["label", "role", "plate_key", "source"])
    return m.assign(is_heldout_batch=False)


def test_map_perfect_separation_is_one():
    m = _meta()
    centers = {"A": [10.0, 0.0], "B": [0.0, 10.0], "__control__": [-10.0, -10.0]}
    x = np.array([centers[lab] for lab in m.label]) + np.random.default_rng(0).normal(0, 0.01, (len(m), 2))
    res, _ = replicate_map(x, m, null_size=100, alpha=0.05)
    assert res["group_col"] == "source" and res["mAP"] > 0.999


def test_map_batch_vs_plate_grouping_differs():
    m = _meta()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(len(m), 4))
    for (lab, b), idx in m[m.role == "perturbation"].groupby(["label", "source"]).groups.items():
        x[list(idx)] = x[idx[0]]
    by_batch, _ = replicate_map(x, m, null_size=100, alpha=0.05)
    by_plate, _ = replicate_map(x, m, null_size=100, alpha=0.05, group_col="plate_key")
    assert by_plate["mAP"] > by_batch["mAP"]
