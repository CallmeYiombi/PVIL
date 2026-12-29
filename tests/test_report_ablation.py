"""Ablation report over two and three datasets."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("report_ablation", REPO / "scripts/report_ablation.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_three_dataset_config_keeps_two_dataset_rows():
    r2, l2 = R.report("configs/judge/E1_3seed.yaml", "val", "x")
    r3, l3 = R.report("configs/judge/E1_3seed_3ds.yaml", "val", "x")
    assert list(r2) == ["rxrx1", "jump_cp"] and list(r3) == ["rxrx1", "jump_cp", "rxrx3_core"]
    assert R.J.jsonable(r2) == R.J.jsonable({k: r3[k] for k in r2})
    assert l3[-3:-1] == l2[-2:] and l3[-1].startswith("| rxrx3_core |")
    assert "--config" not in l2[2] and "--config configs/judge/E1_3seed_3ds.yaml" in l3[2]
    assert R.abl_runs("rxrx3_core") == [f"E1abl/pvil11_noview/rxrx3_core/seed{k}" for k in (0, 1, 2)]
