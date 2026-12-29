"""Saving and restoring the training state at epoch boundaries, used by scripts/train.py.

last.pt holds everything needed to continue with the next epoch: the trainable parameters, the
optimiser, the scheduler, the random states (torch CPU and CUDA, the augmentation generator and
the sampler), the early-stopping state, the evidence-gate moving averages and the contents of the
best checkpoint. Frozen weights are not stored, since the config determines them.
After an interruption training continues from the last completed epoch; an epoch that was in
progress is run again from its start, as no mid-epoch state is stored.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import torch

FORMAT = 1


def atomic_save(obj, path: str | Path) -> None:
    """Write to a temporary file, fsync it and swap it in, so a crash during the write leaves the
    previous file intact."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rng_state(gen: torch.Generator, sampler) -> dict:
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "gen": gen.get_state(), "sampler": sampler.rng.bit_generator.state, "sampler_queue": sampler._queue.copy()}


def set_rng_state(st: dict, gen: torch.Generator, sampler) -> None:
    torch.set_rng_state(st["torch"])
    if st["cuda"] is not None:
        torch.cuda.set_rng_state(st["cuda"])
    gen.set_state(st["gen"])
    sampler.rng.bit_generator.state = st["sampler"]
    sampler._queue = st["sampler_queue"].copy()


def load_modules(modules: dict, sd: dict) -> None:
    """Load a trainable_state (<name>.<key>) into the modules, failing if any trainable parameter is missing."""
    used = set()
    for name, mod in modules.items():
        part = {k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")}
        need = {k for k, p in mod.named_parameters() if p.requires_grad}
        if need - set(part):
            raise ValueError(f"last.pt has no trainable parameters for {name}: {sorted(need - set(part))[:5]}")
        _, unexpected = mod.load_state_dict(part, strict=False)
        if unexpected:
            raise ValueError(f"last.pt holds keys that {name} does not have: {unexpected[:5]}")
        used |= {f"{name}.{k}" for k in part}
    if set(sd) - used:
        raise ValueError(f"last.pt holds unused keys: {sorted(set(sd) - used)[:5]}")


def check_fingerprint(saved: dict, now: dict) -> None:
    """Refuse to continue when the config or the data differ, so a run cannot silently become a different one."""
    diff = [k for k in sorted(set(saved) | set(now)) if saved.get(k) != now.get(k)]
    if diff:
        raise RuntimeError(f"last.pt does not match the current settings: {diff}. To train from scratch, move the previous outputs aside or pass --fresh")


def truncate_csv(path: str | Path, column: str, keep) -> int:
    """Drop the rows of an interrupted epoch, keeping the rows for which keep(int(row[column])) holds
    and returning how many were dropped.
    A final line left half-written, with the wrong number of columns, is dropped as well."""
    path = Path(path)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    i = head.index(column)
    kept = [r for r in body if len(r) == len(head) and keep(int(r[i]))]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows([head] + kept)
    os.replace(tmp, path)
    return len(body) - len(kept)
