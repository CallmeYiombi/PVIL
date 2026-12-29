"""Held-out evaluation guards. No test-batch data are read."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from pvil.data.dataset import HeldOutAccessError  # noqa: E402
from pvil.eval import heldout as H  # noqa: E402


def test_assemble_orders_by_crop_index():
    dev_idx, ev_idx = np.array([0, 2, 5, 6]), np.array([1, 3, 4])
    dev, ev = dev_idx[:, None] * np.ones((1, 3)), ev_idx[:, None] * np.ones((1, 3))
    emb, idx = H.assemble(dev, dev_idx, ev, ev_idx)
    assert idx.tolist() == list(range(7)) and np.array_equal(emb[:, 0], np.arange(7))


def test_assemble_rejects_overlap_and_shape():
    with pytest.raises(ValueError):
        H.assemble(np.zeros((2, 3)), np.array([0, 1]), np.zeros((1, 3)), np.array([1]))
    with pytest.raises(ValueError):
        H.assemble(np.zeros((2, 3)), np.array([0, 1]), np.zeros((1, 4)), np.array([2]))
    with pytest.raises(ValueError):
        H.assemble(np.zeros((2, 3)), np.array([0]), np.zeros((1, 3)), np.array([2]))


def test_open_test_guard(tmp_path, monkeypatch):
    cfg = "configs/E1/a1_c_rxrx1.yaml"
    lst = tmp_path / "open.list"
    lst.write_text(f"# fixed list\n{cfg}   # A1-C\n\nconfigs/E1/b2_rxrx1.yaml\n")
    monkeypatch.delenv(H.OPEN_ENV, raising=False)
    monkeypatch.delenv(H.LIST_ENV, raising=False)
    with pytest.raises(HeldOutAccessError):
        H.check_open_test(str(REPO / cfg), REPO)
    monkeypatch.setenv(H.OPEN_ENV, "1")
    with pytest.raises(HeldOutAccessError):
        H.check_open_test(str(REPO / cfg), REPO)
    monkeypatch.setenv(H.LIST_ENV, str(lst))
    with pytest.raises(HeldOutAccessError):
        H.check_open_test(str(REPO / "configs/E1/c2_rxrx1_seed1.yaml"), REPO)
    got = H.check_open_test(str(REPO / cfg), REPO)
    assert got["sha256"] == H.sha256(lst)
    assert H.read_list(lst) == [cfg, "configs/E1/b2_rxrx1.yaml"]


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.backbone.requires_grad_(False)
        self.head = torch.nn.Linear(2, 2)


def test_load_image_weights_checks_keys():
    m = _Toy()
    good = {f"model.head.{k}": torch.full_like(v, 7.0) for k, v in m.head.state_dict().items()}
    H.load_image_weights(m, good | {"pert.x": torch.zeros(1)})
    assert torch.all(m.head.weight == 7.0)
    with pytest.raises(ValueError):
        H.load_image_weights(_Toy(), {"model.head.weight": torch.zeros(2, 2)})
    with pytest.raises(ValueError):
        H.load_image_weights(_Toy(), good | {"model.extra": torch.zeros(1)})


_SRC = REPO / "results/E1/a1_c/rxrx1/seed0"


@pytest.mark.skipif(not (_SRC / "metrics_val.json").exists(), reason="stored A1-C RxRx1 result not available")
def test_judge_reads_heldout_files(tmp_path):
    import judge_e1 as J
    dst = tmp_path / "E1/a1_c/rxrx1/seed0"
    dst.mkdir(parents=True)
    m = json.loads((_SRC / "metrics_val.json").read_text())
    m["eval_split"] = "heldout"
    (dst / "metrics.json").write_text(json.dumps(m))
    shutil.copy(_SRC / "per_perturbation_val.csv", dst / "per_perturbation.csv")
    shutil.copy(_SRC / "config.yaml", dst / "config.yaml")
    r = J.load_run("E1/a1_c/rxrx1/seed0", "rxrx1", 0, "heldout", root=tmp_path)
    assert r["post_harmony"]["r10"].mean() == pytest.approx(m["metrics"]["post_harmony"]["recall"]["R@10"], abs=1e-12)
    assert J.load_run("E1/a1_c/rxrx1/seed0", "rxrx1", 0, "val", root=tmp_path) is None
    m["eval_split"] = "val"
    (dst / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit):
        J.load_run("E1/a1_c/rxrx1/seed0", "rxrx1", 0, "heldout", root=tmp_path)


def test_open_test_guard_input_view(tmp_path, monkeypatch):
    a, b = "configs/E1/a1_c_rxrx1.yaml", "configs/E1/b2_rxrx1.yaml"
    lst = tmp_path / "open.list"
    lst.write_text(f"# fixed list\n{a}\n{b}    S   # B2 on S\n")
    monkeypatch.setenv(H.OPEN_ENV, "1")
    monkeypatch.setenv(H.LIST_ENV, str(lst))
    assert H.read_list(lst) == [a, f"{b} S"]
    H.check_open_test(str(REPO / a), REPO)
    H.check_open_test(str(REPO / b), REPO, input_view="S")
    with pytest.raises(HeldOutAccessError):
        H.check_open_test(str(REPO / a), REPO, input_view="S")
    with pytest.raises(HeldOutAccessError):
        H.check_open_test(str(REPO / b), REPO)
    with pytest.raises(HeldOutAccessError):
        H.check_open_test(str(REPO / b), REPO, input_view="N")


def test_first_open_list_unchanged():
    lst = REPO / "configs/judge/test_open_E1.list"
    items = H.read_list(lst)
    assert len(items) == 52 and all(len(x.split()) == 1 and x.endswith(".yaml") for x in items)


def test_check_saved_config():
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"dataset": "rxrx1", "view": "C", "seed": 0, "model": {"backbone": "x"}, "paths": {"a": 1}})
    H.check_saved_config(cfg, OmegaConf.create({**OmegaConf.to_container(cfg), "paths": {"a": 2}}), "t")
    with pytest.raises(SystemExit):
        H.check_saved_config(cfg, OmegaConf.create({**OmegaConf.to_container(cfg), "view": "S"}), "t")
    with pytest.raises(SystemExit):
        H.check_saved_config(cfg, OmegaConf.create({**OmegaConf.to_container(cfg), "model": {"backbone": "y"}}), "t")
