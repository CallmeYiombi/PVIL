"""Train one run: the benchmark recipe, PVIL (`pvil:` block) or an adjusted baseline (`baseline:` block).

Run: python scripts/train.py <config.yaml> [--max-steps N] [--fresh]

P-strict stops early on the validation batch and never reads the held-out batch; P-orig, used only for the
benchmark reproduction, validates on the held-out batch. An interrupted run continues from last.pt when
the same command is repeated.

Output: results/<experiment>/<method>/<dataset>/seed<k>/ (config, logs, timing), best.pt and last.pt under
ckpt_dir, and cells.npy (embeddings of the best checkpoint) under embeddings_dir
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.data.dataset import BalancedBatchSampler, CropStore, steps_per_epoch  # noqa: E402
from pvil.data.splits import run_split  # noqa: E402
from pvil.baselines.regularizers import ADVERSARIAL, MIXED, TYPES, regularizer  # noqa: E402
from pvil.data.views import build_batch, build_mixed, build_pair  # noqa: E402
from pvil.eval import run_info  # noqa: E402
from pvil import resume as rs  # noqa: E402
from pvil.losses.contrastive import LearnableTemperature, multi_positive_infonce  # noqa: E402
from pvil.losses.pvil import (VIEW_MODES, VIEW_PAIRS_C, EvidenceGate, check_align_opts, check_v4,  # noqa: E402
                              check_view_opts, gate_keys, needs_pairs, pvil3_loss, pvil_loss)
from pvil.models.cpbg import ImageEncoder, PertEncoder  # noqa: E402
from pvil.models.foundation import build_image_encoder, family_of  # noqa: E402
from pvil.models.pvil import BatchDiscriminator, PVILEncoder, component_dims, grl_coef, retrieval_components  # noqa: E402
from pvil.models.infer import embed_cells, img2pert_macro_r1  # noqa: E402

GPU_QUERY = "index,name,utilization.gpu,memory.used,memory.total"


def load_config(path: str):
    exp = OmegaConf.load(path)
    cfg = OmegaConf.merge(OmegaConf.load(REPO / exp.base), exp)
    missing = sorted(OmegaConf.missing_keys(cfg))
    if missing:
        raise ValueError(f"{path}: keys without a value (???): {missing}")
    cfg.paths = OmegaConf.to_container(OmegaConf.load(REPO / "configs/paths.yaml"), resolve=True)
    return cfg


class GpuLogger(threading.Thread):

    def __init__(self, path: Path, interval: float, append: bool = False):
        super().__init__(daemon=True)
        self.append = append and path.exists()
        self.path, self.interval, self.stop = path, interval, threading.Event()

    def snapshot(self):
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        gpus = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip().splitlines()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
        uuids = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip().splitlines()
        idx_of = {u.split(", ")[1]: u.split(", ")[0] for u in uuids}
        n_apps = {}
        for a in apps:
            gi = idx_of.get(a.split(", ")[0])
            n_apps[gi] = n_apps.get(gi, 0) + 1
        with open(self.path, "a") as f:
            for g in gpus:
                f.write(f"{ts}, {g}, {n_apps.get(g.split(', ')[0], 0)}\n")

    def run(self):
        if not self.append:
            self.path.write_text(f"time, {GPU_QUERY}, n_processes\n")
        while not self.stop.is_set():
            self.snapshot()
            self.stop.wait(self.interval)


def add_counts(acc, pick: torch.Tensor, n: int):
    c = torch.bincount(pick, minlength=n)
    return c if acc is None else acc + c


def grad_diag_row(model, parts: dict, w: dict) -> list:
    sets = {"shared": [p for p in model.backbone.parameters() if p.requires_grad] + list(model.adapter.parameters()),
            "head_c": list(model.head.head_c.parameters()), "head_n": list(model.head.head_n.parameters())}
    flat = [p for ps in sets.values() for p in ps]
    gs = {}
    for name, term in (("task", w["lambda_mix"] * parts["task_M"]), ("view", w["lambda_view"] * parts["view"])):
        g = torch.autograd.grad(term, flat, retain_graph=True, allow_unused=True)
        gs[name] = [torch.zeros_like(p) if gi is None else gi for p, gi in zip(flat, g)]
    row, o = [], 0
    for ps in sets.values():
        gt = torch.cat([g.flatten().float() for g in gs["task"][o:o + len(ps)]])
        gv = torch.cat([g.flatten().float() for g in gs["view"][o:o + len(ps)]])
        o += len(ps)
        nt, nv = gt.norm(), gv.norm()
        row += [float(nt), float(nv), float((gt @ gv) / (nt * nv).clamp_min(1e-30))]
    return row


GRAD_DIAG_COLS = [f"{s}_{k}" for s in ("shared", "head_c", "head_n") for k in ("g_task", "g_view", "cos")]


def param_groups(model, pert, tau, lr, wd, extra_head=()):
    """Adapter, learnable perturbation table and extra heads use the head learning rate without weight decay."""
    lora = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head = list(model.head.parameters()) + list(pert.head.parameters()) + [p for m in extra_head for p in m.parameters()]
    other = list(model.adapter.parameters()) + (list(pert.learned.parameters()) if pert.learned is not None else [])
    return [{"name": "head", "params": head, "lr": lr.head, "weight_decay": wd.head},
            {"name": "lora", "params": lora, "lr": lr.lora, "weight_decay": wd.lora},
            {"name": "adapter_table", "params": other, "lr": lr.head, "weight_decay": 0.0},
            {"name": "tau", "params": list(tau.parameters()), "lr": lr.tau, "weight_decay": wd.tau}]


def trainable_state(model, pert, tau, discs: dict | None = None) -> dict:
    sd = {f"model.{k}": v for k, v in model.state_dict().items() if "lora_" in k or not k.startswith("backbone.")}
    sd |= {f"pert.{k}": v for k, v in pert.state_dict().items() if k != "table"}
    sd |= {f"tau.{k}": v for k, v in tau.state_dict().items()}
    for name, d in (discs or {}).items():
        sd |= {f"disc_{name}.{k}": v for k, v in d.state_dict().items()}
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def load_trainable(model, pert, tau, sd: dict):
    for prefix, mod in (("model.", model), ("pert.", pert), ("tau.", tau)):
        part = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        missing, unexpected = mod.load_state_dict(part, strict=False)
        assert not unexpected, unexpected


class Batches(torch.utils.data.Dataset):

    def __init__(self, store: CropStore, batch_ids: np.ndarray, with_all: bool = False):
        self.store, self.batch_ids, self.with_all = store, batch_ids, with_all

    def __getitem__(self, idx):
        img, nuc, cell, lab, *ma = self.store.load(idx, with_all=self.with_all)
        return (img, nuc, cell, lab, torch.from_numpy(self.store.density[idx]), torch.from_numpy(self.batch_ids[idx]), *ma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test; results go to seed<k>_smoke")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--fresh", action="store_true", help="ignore last.pt and start again")
    args = ap.parse_args()
    t_wall0 = time.time()
    cfg = load_config(args.config)
    tr = cfg.train
    smoke = args.max_steps is not None
    tag = f"seed{cfg.seed}" + ("_smoke" if smoke else "")
    rel = Path(cfg.experiment) / cfg.method / cfg.dataset / tag
    out = REPO / cfg.paths.results_dir / rel
    ckpt_dir = Path(cfg.paths.ckpt_dir) / rel
    emb_dir = Path(cfg.paths.embeddings_dir) / rel
    for d in (out, ckpt_dir, emb_dir):
        d.mkdir(parents=True, exist_ok=True)

    if cfg.protocol not in ("P-orig", "P-strict"):
        raise NotImplementedError(f"protocol {cfg.protocol}")
    strict = cfg.protocol == "P-strict"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator(device="cuda").manual_seed(cfg.seed)

    pre = OmegaConf.load(REPO / cfg.preprocess_config)
    val_batch, heldout_batch, exclude_sources = run_split(cfg, REPO)
    store = CropStore(Path(cfg.paths.crop_cache_dir) / cfg.dataset, val_batch=val_batch,
                      heldout_batch=heldout_batch, exclude_sources=exclude_sources)
    dna_idx = list(pre.channels.names).index(pre.channels.nucleus)
    train_idx = store.indices("train")
    val_idx = store.indices("val") if strict else store.indices("heldout", allow_test=True)
    spe = steps_per_epoch(len(train_idx), tr.batch_size)
    total_steps = tr.max_epochs * spe
    n_slots = tr.perts_per_batch - (1 if tr.include_controls_every_batch else 0)
    sampler = BalancedBatchSampler(store.cells, train_idx, n_perts=n_slots, k=tr.samples_per_pert,
                                   n_control=tr.samples_per_pert if tr.include_controls_every_batch else 0,
                                   steps_per_epoch=spe if not smoke else args.max_steps, seed=cfg.seed)

    table = None
    if cfg.pert_embedding != "learned":
        z = np.load(Path(cfg.paths.pert_emb_dir) / f"{cfg.pert_embedding}.npz")
        pos = {l: i for i, l in enumerate(z["labels"])}
        table = torch.from_numpy(z["emb"][[pos[p] for p in store.perts]])
    m = cfg.model
    pv = cfg.get("pvil")
    bl = cfg.get("baseline")
    if bl is not None:
        assert pv is None and bl.type in TYPES, bl
        assert cfg.view == "C", "baselines validate and infer on the C view"
    train_sources = sorted(store.cells.source.astype(str).iloc[train_idx].unique())
    bmap = {b: i for i, b in enumerate(train_sources)}
    batch_ids = store.cells.source.astype(str).map(bmap).fillna(-1).astype(np.int64).to_numpy()
    stab = tr.get("adv_stab") or {}
    disc_norm = bool(stab.get("disc_input_norm", False))
    disc_clip = stab.get("disc_grad_clip")
    gate = None
    if pv is None:
        model = build_image_encoder(cfg, store.meta["n_channels"], channel_names=list(pre.channels.names),
                                    grad_checkpointing=tr.get("grad_checkpointing", False)).cuda()
        discs = {}
        if bl is not None and bl.type in ADVERSARIAL:
            discs = {"z": BatchDiscriminator(m.image_head.out_dim, m.pert_head.out_dim if bl.type == "b4" else 0,
                                             len(train_sources), bl.disc_hidden,
                                             normalize_input=disc_norm).cuda()}
            grl_warm = max(1, int(bl.grl_warmup_frac * total_steps))
    else:
        dims = component_dims(pv)
        v2 = "n" in dims
        assert sum(dims[k] for k in retrieval_components(dims)) == m.image_head.out_dim
        model = PVILEncoder(store.meta["n_channels"], m.backbone, OmegaConf.to_container(m.lora), dims,
                            grad_checkpointing=tr.get("grad_checkpointing", False)).cuda()
        lam_keys = ("lambda_b", "lambda_c", "lambda_n") if v2 else ("lambda_x", "lambda_c")
        w = {k: float(pv[k]) for k in ("beta", "lambda_view", "lambda_null") + lam_keys}
        if v2:
            w["lambda_task_n"] = float(pv.get("lambda_task_n", 0.0))
            w["lambda_cat"] = float(pv.get("lambda_cat", 0.0))
            w["task_c_weight"] = float(pv.get("task_c_weight", 1.0))
            w["lambda_mix"] = float(pv.get("lambda_mix", 0.0))
            mix_views = tuple(pv.get("mix_views", ("C", "S", "CD", "SD")))
            assert w["lambda_mix"] > 0 or w["task_c_weight"] > 0, "no task term"
            if pv.get("variant") == "v4":
                check_v4(w, mix_views)
            w["lambda_align"] = float(pv.get("lambda_align", 0.0))
            align_view = str(pv.get("align_view", "C"))
            align_comps = tuple(pv.get("align_comps", ("c", "n")))
            if w["lambda_align"] < 0:
                raise ValueError(f"pvil.lambda_align {w['lambda_align']}")
            if w["lambda_align"] > 0:
                check_align_opts(align_view, align_comps)
                print(f"PVIL alignment term: lambda_align {w['lambda_align']:g}, CORAL([{'; '.join('z_' + k for k in align_comps)}]"
                      f"({align_view}))", flush=True)
        view_pairs_c = tuple(tuple(p) for p in pv.get("view_pairs_c", VIEW_PAIRS_C))
        view_mode = str(pv.get("view_mode", "cos"))
        tau_view = float(pv.get("tau_view", 0.1))
        if view_mode not in VIEW_MODES or not tau_view > 0:
            raise ValueError(f"pvil.view_mode {view_mode!r} / tau_view {tau_view}")
        if view_mode != "cos" and not v2:
            raise ValueError("view_mode cnce and nce need the three-component PVIL")
        view_center_c = dict(pv.view_center_c) if pv.get("view_center_c") is not None else None
        view_center_n = pv.get("view_center_n")
        view_negatives = str(pv.get("view_negatives", "all"))
        view_pair_n = pv.get("view_pair_n", True)
        if not isinstance(view_pair_n, bool):
            raise ValueError(f"pvil.view_pair_n {view_pair_n!r}: true|false")
        check_view_opts(view_mode, view_pairs_c, view_center_c, view_center_n, view_negatives, view_pair_n)
        print(f"PVIL view_pairs_c {view_pairs_c}, view_center_c {view_center_c}, view_center_n {view_center_n}, "
              f"view_negatives {view_negatives}, view_pair_n {view_pair_n}", flush=True)
        view_gate_cfg = pv.get("view_gate")
        if view_gate_cfg is not None:
            vg = OmegaConf.to_container(view_gate_cfg)
            if set(vg) != {"mode", "warmup_epochs", "margin", "ema"} or vg["mode"] != "evidence":
                raise ValueError(f"pvil.view_gate {vg}: {{mode: evidence, warmup_epochs, margin, ema}}")
            if view_mode != "ccie" or not v2:
                raise ValueError("pvil.view_gate needs the three-component PVIL with view_mode ccie")
            gate = EvidenceGate(gate_keys(view_pairs_c, view_pair_n), warmup_steps=int(vg["warmup_epochs"]) * spe,
                                margin=float(vg["margin"]), ema=float(vg["ema"]))
            print(f"PVIL view_gate {vg}: warm-up {gate.warmup} steps, pairs {gate.pairs}", flush=True)
        grad_diag_every = pv.get("grad_diag_every")
        grad_diag_at = ({0, 10, 50, 100, 200, 500} | set(range(0, total_steps + 1, int(grad_diag_every)))
                        if grad_diag_every else set())
        print(f"PVIL view_mode {view_mode}, tau_view {tau_view}, grad_diag_every {grad_diag_every}", flush=True)
        disc_comps = [k[len("lambda_"):] for k in lam_keys if not v2 or w[k] > 0]
        discs = {k: BatchDiscriminator(dims[k], m.pert_head.out_dim, len(train_sources), pv.disc_hidden,
                                        normalize_input=disc_norm).cuda()
                 for k in disc_comps}
        if v2 and w["lambda_cat"] > 0:
            discs["cat"] = BatchDiscriminator(dims["c"] + dims["n"], m.pert_head.out_dim if pv.get("cat_conditional", True) else 0,
                                              len(train_sources), pv.disc_hidden, normalize_input=disc_norm).cuda()
        grl_warm = max(1, int(pv.grl_warmup_frac * total_steps))
        need_pairs = not v2 or needs_pairs(w)
        if v2 and pv.get("variant") == "v4":
            assert not discs, "no discriminator expected here"
        print(f"PVIL paired forward: {need_pairs}, discriminators: {sorted(discs)}", flush=True)
    pert = PertEncoder(store.n_perts, m.pert_head.out_dim, table=table, learned_dim=cfg.learned_pert_dim).cuda()
    tau = LearnableTemperature(cfg.loss.tau_init, tuple(cfg.loss.tau_clamp)).cuda()
    groups = param_groups(model, pert, tau, tr.lr, tr.weight_decay, extra_head=list(discs.values()))
    opt = torch.optim.AdamW(groups, betas=tuple(tr.optimizer.betas))
    warm = max(1, int(tr.schedule.warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    params = [p for g in groups for p in g["params"]]
    disc_ids = {id(p) for d in discs.values() for p in d.parameters()}
    clip_sets = ([([p for p in params if id(p) not in disc_ids], tr.grad_clip),
                  ([p for p in params if id(p) in disc_ids], float(disc_clip))]
                 if disc_clip is not None and disc_ids else [(params, tr.grad_clip)])

    info = run_info.collect(args.config, cfg.seed, protocol=cfg.protocol, fold=None, dataset=cfg.dataset,
                            method=cfg.method, view=cfg.view, smoke=smoke, data_version=store.meta,
                            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                            gpu_name=torch.cuda.get_device_name(0), n_train_crops=int(len(train_idx)), density_range=list(store.density_range),
                            n_val_crops=int(len(val_idx)), val_batch=val_batch, steps_per_epoch=spe, n_perts=store.n_perts,
                            n_trainable_params=int(sum(p.numel() for p in params)), train_batches=train_sources,
                            pvil=OmegaConf.to_container(pv) if pv is not None else None,
                            baseline=OmegaConf.to_container(bl) if bl is not None else None,
                            backbone_family=family_of(m), backbone_weights_sha256=getattr(model, "weights_sha256", None))
    last_path = ckpt_dir / "last.pt"
    modules = {"model": model, "pert": pert, "tau": tau} | {f"disc_{k}": d for k, d in discs.items()}
    fingerprint = {"config": OmegaConf.to_yaml(cfg, resolve=True), "steps_per_epoch": spe,
                   "cells_parquet_sha256": store.meta.get("cells_parquet_sha256")}
    last = None
    if last_path.exists() and not smoke and not args.fresh:
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if last["format"] != rs.FORMAT:
            raise RuntimeError(f"last.pt has format {last['format']}, expected {rs.FORMAT}")
        rs.check_fingerprint(last["fingerprint"], fingerprint)
        rs.load_modules(modules, last["state"])
        opt.load_state_dict(last["opt"])
        sched.load_state_dict(last["sched"])
        if gate is not None:
            gate.ratio = dict(last["gate_ratio"])
        rs.atomic_save(last["best_ckpt"], ckpt_dir / "best.pt")
        rlog = out / "resume_log.json"
        hist = json.loads(rlog.read_text()) if rlog.exists() else []
        hist.append({"after_epoch": last["epoch"], "timestamp_utc": info["timestamp_utc"], "git_hash": info["git_hash"],
                     "first_git_hash": last["git_hash"], "gpu": info["cuda_visible_devices"]})
        rlog.write_text(json.dumps(hist, indent=2, ensure_ascii=False))
        print(f"== resuming after epoch {last['epoch']} (step {last['step']}, best {last['best']:.4f}, bad {last['bad']})", flush=True)
    else:
        run_info.save(out, info)
        OmegaConf.save(cfg, out / "config.yaml")
    git_hash0 = last["git_hash"] if last else info["git_hash"]

    def open_log(name: str, header: list, column: str, keep):
        path = out / name
        if last is not None and path.exists():
            rs.truncate_csv(path, column, keep)
            f = open(path, "a", newline="")
            return f, csv.writer(f)
        f = open(path, "w", newline="")
        wr = csv.writer(f)
        wr.writerow(header)
        return f, wr

    gpu_log = GpuLogger(out / "gpu_log.csv", cfg.gpu_log_interval_sec, append=last is not None)
    gpu_log.start()

    v2 = pv is not None and pv.get("dim_n") is not None
    with_all = cfg.view == "N" or v2
    loader = torch.utils.data.DataLoader(Batches(store, batch_ids, with_all), batch_size=None, sampler=sampler, num_workers=args.workers,
                                         pin_memory=True, persistent_workers=True, prefetch_factor=4)
    aug = OmegaConf.to_container(tr.augment)
    size = cfg.data.input_size
    patch = {"size": cfg.data.views.cd_patch_size, "inset": cfg.data.views.cd_patch_inset}
    terms = (["task_C", "task_S", "view_c", "view_n", "null_nS", "null_bN", "null_bS", "inv_b", "inv_c", "inv_n",
              "disc_acc_b", "disc_acc_c", "disc_acc_n", "task_n", "inv_cat", "disc_acc_cat", "task_M",
              "view_c_CN", "view_c_CS", "view_c_NS", "view_valid_frac", "view_neg_per_anchor",
              "gate_c_CN", "gate_c_CS", "gate_c_NS", "gate_n", "view_base",
              "evid_c_CN", "evid_c_CS", "evid_c_NS", "evid_n", "align", "grl"] if v2
             else ["task_C", "task_S", "view", "null", "inv_x", "inv_c", "disc_acc_x", "disc_acc_c", "grl"] if pv is not None
             else ["task", "reg", "disc_acc", "grl"] if bl is not None else [])
    tlog, tw = open_log("train_log.csv", ["epoch", "step", "loss", "tau", "lr_head", "lr_lora", "samples_per_sec",
                                          "data_wait_frac"] + terms, "epoch", lambda e: e <= last["epoch"])
    term_hist: dict = {k: [] for k in terms}
    elog, ew = open_log("epoch_log.csv", ["epoch", "train_loss", "val_macro_img2pert_r1", "train_sec", "val_sec", "best"],
                        "epoch", lambda e: e <= last["epoch"])

    gdw = None
    if pv is not None and v2 and grad_diag_at and w["lambda_view"] > 0 and need_pairs:
        gdf, gdw = open_log("grad_diag.csv", ["step"] + GRAD_DIAG_COLS, "step", lambda s: s < last["step"])
    n_invalid_run = 0
    best, bad, step = -1.0, 0, 0
    view_counts = None
    t_train = t_val = 0.0
    max_epochs = 1 if smoke else tr.max_epochs
    epoch, best_ckpt, wall_prev, resumed = 0, None, 0.0, []
    if last is not None:
        epoch, step, best, bad, best_ckpt = (last[k] for k in ("epoch", "step", "best", "bad", "best_ckpt"))
        n_invalid_run, t_train, t_val, wall_prev = (last[k] for k in ("n_invalid_run", "t_train", "t_val", "wall_sec"))
        view_counts = last["view_counts"].cuda() if last["view_counts"] is not None else None
        term_hist = {k: list(last["term_tail"][k]) for k in terms}
        resumed = last["resumed"] + [epoch]
        rs.set_rng_state(last["rng"], gen, sampler)
    for epoch in range(epoch + 1, max_epochs + 1):
        if bad >= tr.early_stopping.patience:
            epoch -= 1
            break
        t0 = time.time()
        losses, t_wait, t_win, n_win = [], 0.0, time.time(), 0
        t_fetch = time.time()
        for batch in loader:
            t_wait += time.time() - t_fetch
            img, nuc, cell, lab, dens, bid, *ma = (t.cuda(non_blocking=True) for t in batch)
            ma = tuple(ma) or None
            if pv is None:
                if bl is not None and bl.type in MIXED:
                    x, pick = build_mixed(img, nuc, cell, views=tuple(bl.views), dna_idx=dna_idx, size=size, augment=aug,
                                          gen=gen, density=dens, patch=patch)
                    view_counts = add_counts(view_counts, pick, len(bl.views))
                else:
                    x = build_batch(img, nuc, cell, view=cfg.view, dna_idx=dna_idx, size=size, augment=aug, gen=gen,
                                    density=dens, patch=patch, masks_all=ma)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z_img = model(x)
                    z_pert = pert(lab)
                loss = multi_positive_infonce(z_img, z_pert, lab, tau())
                if bl is not None:
                    gamma = grl_coef(step, grl_warm, bl.grl_target) if discs else 0.0
                    parts = regularizer(bl.type, z_img, z_pert, bid, discs.get("z"), gamma)
                    task = loss
                    loss = task + float(bl.get("lambda", 0.0)) * parts["reg"]
                    nan = torch.tensor(float("nan"), device=loss.device)
                    vals = torch.stack([task.detach().float(), parts["reg"].detach().float(),
                                        parts.get("disc_acc", nan).float()]).tolist()
                    for k, v in zip(terms, vals + [gamma]):
                        term_hist[k].append(v)
            elif v2:
                b = len(lab)
                xs, vnames = {}, ()
                if need_pairs:
                    xs = build_pair(img, nuc, cell, views=("C", "N", "S"), dna_idx=dna_idx, size=size, augment=aug,
                                    gen=gen, density=dens, patch=patch, masks_all=ma)
                    vnames = ("C", "N", "S")
                if w["lambda_mix"] > 0:
                    xs["M"], pick = build_mixed(img, nuc, cell, views=mix_views, dna_idx=dna_idx, size=size, augment=aug,
                                                gen=gen, density=dens, patch=patch)
                    view_counts = add_counts(view_counts, pick, len(mix_views))
                    vnames = vnames + ("M",)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    comps = model.components(torch.cat([xs[v] for v in vnames]))
                    z_pert = pert(lab)
                z = {v: {k: c[i * b:(i + 1) * b] for k, c in zip(dims, comps)} for i, v in enumerate(vnames)}
                gamma = grl_coef(step, grl_warm, pv.grl_target)
                parts = pvil3_loss(z, z_pert, lab, bid, tau(), discs, gamma, w, null_mode=pv.null_mode,
                                   view_pairs_c=view_pairs_c, view_mode=view_mode, tau_view=tau_view,
                                   view_center_c=view_center_c, view_center_n=view_center_n, view_negatives=view_negatives,
                                   view_pair_n=view_pair_n, view_gate=gate.gates(step) if gate is not None else None,
                                   align_view=align_view, align_comps=align_comps)
                loss = parts["total"]
                nan = torch.tensor(float("nan"), device=loss.device)
                if gate is not None:
                    for k, v in gate.evidence().items():
                        parts[f"evid_{k}" if k.startswith("c_") else "evid_n"] = torch.tensor(v, device=loss.device)
                vals = torch.stack([parts.get(k, nan).float() for k in terms[:-1]]).tolist()
                for k, v in zip(terms, vals + [gamma]):
                    term_hist[k].append(v)
                if gate is not None:
                    tv = dict(zip(terms, vals))
                    gate.update({k: tv[f"view_{k}" if k.startswith("c_") else "view_n"] for k in gate.pairs}, tv["view_base"])
                vf = vals[terms.index("view_valid_frac")]
                if not math.isnan(vf):
                    n_invalid_run = n_invalid_run + 1 if vf == 0 else 0
                    if n_invalid_run >= 3:
                        raise RuntimeError(f"step {step}: three batches in a row without a valid negative")
                if view_mode != "cos" and (any(math.isinf(v) for v in vals) or not math.isfinite(float(loss.detach()))):
                    raise RuntimeError(f"step {step}: Inf or NaN in the loss")
                if gdw is not None and step in grad_diag_at:
                    gdw.writerow([step] + grad_diag_row(model, parts, w))
                    gdf.flush()
            else:
                xs = build_pair(img, nuc, cell, views=("C", "S"), dna_idx=dna_idx, size=size, augment=aug, gen=gen,
                                density=dens, patch=patch)
                b = len(lab)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zc, zx = model.components(torch.cat([xs["C"], xs["S"]]))
                    z_pert = pert(lab)
                gamma = grl_coef(step, grl_warm, pv.grl_target)
                parts = pvil_loss(zc[:b], zx[:b], zc[b:], zx[b:], z_pert, lab, bid, tau(), discs["x"], discs["c"],
                                  gamma, w)
                loss = parts["total"]
                nan = torch.tensor(float("nan"), device=loss.device)
                vals = torch.stack([parts.get(k, nan).float() for k in terms[:-1]]).tolist()
                for k, v in zip(terms, vals + [gamma]):
                    term_hist[k].append(v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for ps, mx in clip_sets:
                torch.nn.utils.clip_grad_norm_(ps, mx)
            opt.step()
            sched.step()
            step += 1
            n_win += len(lab)
            losses.append(loss.item())
            if step % cfg.log_every == 0:
                torch.cuda.synchronize()
                dt = time.time() - t_win
                tw.writerow([epoch, step, np.mean(losses[-cfg.log_every:]), tau().item(), opt.param_groups[0]["lr"],
                             opt.param_groups[1]["lr"], n_win / dt, t_wait / dt]
                            + [np.nanmean(term_hist[k][-cfg.log_every:]) for k in terms])
                tlog.flush()
                print(f"ep {epoch} step {step} loss {np.mean(losses[-cfg.log_every:]):.4f} "
                      f"{n_win / dt:.0f} samples/s (data wait {t_wait / dt:.0%})", flush=True)
                t_win, n_win, t_wait = time.time(), 0, 0.0
            t_fetch = time.time()
        torch.cuda.synchronize()
        t1 = time.time()
        t_train += t1 - t0

        z_val = embed_cells(model, store, val_idx, view=cfg.view, dna_idx=dna_idx, size=size, patch=patch)
        r1 = img2pert_macro_r1(z_val, store.cells.label_idx.to_numpy()[val_idx], pert, store.n_perts)
        ep_val = time.time() - t1
        t_val += ep_val
        improved = r1 > best
        if improved:
            best, bad = r1, 0
            best_ckpt = {"state": trainable_state(model, pert, tau, discs), "epoch": epoch, "val_r1": r1}
            rs.atomic_save(best_ckpt, ckpt_dir / "best.pt")
        else:
            bad += 1
        ew.writerow([epoch, float(np.mean(losses)), r1, t1 - t0, ep_val, improved])
        elog.flush()
        print(f"== epoch {epoch}: loss {np.mean(losses):.4f}, val R@1 {r1:.4f} (best {best:.4f}, bad {bad})", flush=True)
        if not smoke:
            rs.atomic_save({"format": rs.FORMAT, "fingerprint": fingerprint, "git_hash": git_hash0, "epoch": epoch, "step": step,
                            "best": best, "bad": bad, "best_ckpt": best_ckpt, "state": trainable_state(model, pert, tau, discs),
                            "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rs.rng_state(gen, sampler),
                            "gate_ratio": gate.ratio if gate is not None else None, "n_invalid_run": n_invalid_run,
                            "view_counts": view_counts.cpu() if view_counts is not None else None,
                            "term_tail": {k: v[-cfg.log_every:] for k, v in term_hist.items()}, "t_train": t_train, "t_val": t_val,
                            "wall_sec": wall_prev + time.time() - t_wall0, "resumed": resumed}, last_path)
        if bad >= tr.early_stopping.patience:
            break

    t2 = time.time()
    ck = torch.load(ckpt_dir / "best.pt", map_location="cuda")
    load_trainable(model, pert, tau, ck["state"])
    emb_idx = store.indices("dev") if strict else store.indices("all", allow_test=True)
    emb = embed_cells(model, store, emb_idx, view=cfg.view, dna_idx=dna_idx, size=size, patch=patch)
    np.save(emb_dir / "cells.npy", emb.astype(np.float32))
    if strict:
        np.save(emb_dir / "cells_index.npy", emb_idx)
    t_embed = time.time() - t2

    gpu_log.stop.set()
    gpu_log.snapshot()
    timing = {"protocol": cfg.protocol, "epochs_run": epoch, "best_epoch": ck["epoch"], "best_val_r1": ck["val_r1"],
              "steps": step, "batch_size": tr.batch_size, "train_sec": t_train, "val_sec": t_val, "embed_sec": t_embed,
              "wall_sec": wall_prev + time.time() - t_wall0, "gpu_hours_T": (wall_prev + time.time() - t_wall0) / 3600,
              "train_samples_per_sec": step * tr.batch_size / max(t_train, 1e-9),
              "note": "upper bound, measured on a shared GPU"}
    if resumed:
        timing["resumed_after_epochs"] = resumed
    if view_counts is not None:
        names = tuple(bl.views) if bl is not None else mix_views
        timing["view_sampling_counts"] = dict(zip(names, view_counts.tolist()))
    (out / "timing.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False))
    print(json.dumps(timing, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
