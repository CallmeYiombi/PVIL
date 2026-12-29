"""Resuming a run at an epoch boundary gives the uninterrupted result."""

import numpy as np
import pandas as pd
import pytest
import torch

from pvil import resume as rs
from pvil.data.dataset import BalancedBatchSampler


def make(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 / (1 + s))
    cells = pd.DataFrame({"label_idx": np.repeat(np.arange(6), 10), "source": np.tile(["a", "b"], 30),
                          "label": np.repeat([f"p{i}" for i in range(6)], 10)})
    sampler = BalancedBatchSampler(cells, np.arange(60), n_perts=4, k=2, n_control=0, steps_per_epoch=5, seed=seed)
    return model, opt, sched, sampler, torch.Generator().manual_seed(seed)


def run_epoch(model, opt, sched, sampler, gen):
    out = []
    for idx in sampler:
        x = torch.from_numpy(idx).float()[:, None].repeat(1, 4) / 60 + torch.rand(len(idx), 4, generator=gen)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        out.append(loss.item())
    return out


def test_resume_equals_uninterrupted(tmp_path):
    a = make()
    full = [run_epoch(*a) for _ in range(4)]
    b = make()
    part = [run_epoch(*b) for _ in range(2)]
    model, opt, sched, sampler, gen = b
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    rs.atomic_save({"state": state, "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rs.rng_state(gen, sampler)},
                   tmp_path / "last.pt")
    run_epoch(*b)
    model, opt, sched, sampler, gen = c = make(seed=9)
    ck = torch.load(tmp_path / "last.pt", weights_only=False)
    rs.load_modules({"model": model}, ck["state"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    rs.set_rng_state(ck["rng"], gen, sampler)
    assert part + [run_epoch(*c) for _ in range(2)] == full
    assert not (tmp_path / "last.pt.tmp").exists()


def test_load_modules_rejects_missing_and_unknown():
    m = torch.nn.Linear(2, 2)
    sd = {f"model.{k}": v for k, v in m.state_dict().items()}
    with pytest.raises(ValueError, match="no trainable parameters"):
        rs.load_modules({"model": m}, {"model.bias": sd["model.bias"]})
    with pytest.raises(ValueError, match="unused keys"):
        rs.load_modules({"model": m}, sd | {"disc_z.weight": torch.zeros(1)})


def test_fingerprint_mismatch():
    rs.check_fingerprint({"config": "a"}, {"config": "a"})
    with pytest.raises(RuntimeError, match="config"):
        rs.check_fingerprint({"config": "a"}, {"config": "b"})


def test_truncate_csv(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("epoch,x\n1,0.1\n2,0.2\n3,0.3\n3")
    assert rs.truncate_csv(p, "epoch", lambda e: e <= 2) == 2
    assert p.read_text().split() == ["epoch,x", "1,0.1", "2,0.2"]
