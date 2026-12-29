"""Diagnostic, read for interpretation and not part of any verdict or selection: split the R@10 hits of
the JUMP-CP validation query wells by where the hit came from.

The TARGET2 plates share one layout across sources, the same compound sitting in the same well
position. Only the query wells of the validation batch (source_8) are used here.
  hit                 the top ten hold a gallery well of the same compound, which is the well-level
                      value of the fixed R@10
  hit_samelayout      among those, a gallery well on a TARGET2 plate at the same position as the query,
                      that is the shared layout
  hit_other           any other hit, at a different position or on a COMPOUND plate
Input: the stored wells_val.npz (post-Harmony) and the subset definition, whose source_4 rows are not used.
Run: python scripts/diag_jump_layout.py --runs B2=E1/b2 ... --out layout.json [--md table.md]
A run path may name the seeds directly, as name=<run>/seed0,<run>/seed1,..., where the commas separate
  seeds; the table then also reports the seed-averaged macro over query perturbations, in the unit of
  the judged R@10.
--split heldout, once the test is unsealed and with PVIL_OPEN_TEST=1, takes source_4 as the query set
and reads wells.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from diag_jump_target2 import target2_flags  # noqa: E402


def plate_types(include_heldout: bool = False) -> pd.Series:
    held = [str(s) for s in OmegaConf.load(REPO / "configs/splits/jump_cp.yaml").heldout_batch]
    w = pd.read_csv(REPO / "configs/data/jump_cp_wells.csv.gz", usecols=["Metadata_Source", "Metadata_Plate", "Metadata_PlateType"])
    if not include_heldout:
        w = w[~w.Metadata_Source.astype(str).isin(held)]
    w = w.drop_duplicates()
    w["plate_key"] = w.Metadata_Source.astype(str) + "__" + w.Metadata_Plate.astype(str)
    return w.drop_duplicates("plate_key").set_index("plate_key").Metadata_PlateType


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--stage", default="X_pca_harmony", choices=["X_pca", "X_pca_harmony"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--split", choices=["val", "heldout"], default="val")
    args = ap.parse_args()
    if args.split == "heldout" and os.environ.get("PVIL_OPEN_TEST") != "1":
        raise SystemExit("--split heldout applies only once the test is unsealed, with PVIL_OPEN_TEST=1")
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    t2, ptype = target2_flags(), plate_types(include_heldout=args.split == "heldout")
    wfile = "wells_val" if args.split == "val" else "wells"
    macro = {}
    out, lines = {}, ["| run | queries | n wells | hit | hit from the shared layout | hit from other wells |", "|---|---|---|---|---|---|"]
    for name, rels in (s.split("=", 1) for s in args.runs):
        rel_list = rels.split(",")
        per_seed = []
        for k, rel in enumerate(rel_list):
            d = Path(paths.embeddings_dir) / rel if "/seed" in rel else Path(paths.embeddings_dir) / rel / "jump_cp" / "seed0"
            x = np.load(d / f"{wfile}.npz")[args.stage].astype(np.float32)
            m = pd.read_parquet(d / f"{wfile}.parquet")
            m["ptype"] = m.plate_key.map(ptype)
            assert m.ptype.notna().all()
            m["pos"] = m.well_key.astype(str).str.rsplit("_", n=1).str[-1]
            tr = (m.role != "control").to_numpy()
            q, g = tr & m.is_heldout_batch.to_numpy(), tr & ~m.is_heldout_batch.to_numpy()
            xn = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
            top = np.argsort(-(xn[q] @ xn[g].T), axis=1)[:, :10]
            ql, gl = m.label.to_numpy()[q], m.label.to_numpy()[g]
            same = gl[top] == ql[:, None]
            lay = (m.ptype.to_numpy()[g][top] == "TARGET2") & (m.pos.to_numpy()[g][top] == m.pos.to_numpy()[q][:, None])
            qd = pd.DataFrame({"label": ql, "hit": same.any(1), "hit_samelayout": (same & lay).any(1),
                               "hit_other": (same & ~lay).any(1),
                               "only_samelayout": (same & lay).any(1) & ~(same & ~lay).any(1),
                               "qtype": np.where(t2.reindex(ql).to_numpy(), "TARGET2", "nonTARGET2"), "qplate": m.ptype.to_numpy()[q]})
            tab = qd.groupby(["qtype", "qplate"]).agg(n=("hit", "size"), hit=("hit", "mean"), hit_samelayout=("hit_samelayout", "mean"),
                                                      hit_other=("hit_other", "mean"))
            key = name if len(rel_list) == 1 else f"{name}@seed{k}"
            out[key] = {f"{a}|{b}": {kk: float(v) for kk, v in r.items()} for (a, b), r in tab.iterrows()}
            for (a, b), r in tab.iterrows():
                lines.append(f"| {key} | {a} compounds, {b} plates | {int(r.n)} | {r.hit:.4f} | {r.hit_samelayout:.4f} | {r.hit_other:.4f} |")
            cols = ["hit", "hit_samelayout", "hit_other", "only_samelayout"]
            per_seed.append(qd[qd.qtype == "TARGET2"].groupby("label")[cols].mean())
        macro[name] = {kk: float(v) for kk, v in pd.concat(per_seed).groupby(level=0).mean().mean().items()}
    lines += ["", "| run | hit, macro over TARGET2 query perturbations (seed mean) | same position only | hit from other wells |", "|---|---|---|---|"]
    lines += [f"| {n} | {v['hit']:.4f} | {v['only_samelayout']:.4f} | {v['hit_other']:.4f} |" for n, v in macro.items()]
    tt = m[m.role != "control"]
    tt = tt.assign(t2=t2.reindex(tt.label.to_numpy()).to_numpy())
    share = {}
    for typ, gg in tt.groupby("t2"):
        same_n = tot = 0
        for _, h in gg.groupby("label"):
            s, p = h.source.astype(str).to_numpy(), h.pos.to_numpy()
            i, j = np.triu_indices(len(h), 1)
            c = s[i] != s[j]
            same_n += int((p[i][c] == p[j][c]).sum())
            tot += int(c.sum())
        share["TARGET2" if typ else "nonTARGET2"] = {"same_pos_frac": same_n / tot, "n_pairs": tot}
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(tt), 400000), rng.integers(0, len(tt), 400000)
    ok = (tt.source.to_numpy()[a] != tt.source.to_numpy()[b]) & (tt.label.to_numpy()[a] != tt.label.to_numpy()[b])
    share["random_other_compound"] = {"same_pos_frac": float((tt.pos.to_numpy()[a][ok] == tt.pos.to_numpy()[b][ok]).mean()), "n_pairs": int(ok.sum())}
    lines += ["", "share of same-position pairs among the wells of one compound in different sources "
              "(validation and training sources, independent of any model): " +
              ", ".join(f"{k} {v['same_pos_frac']:.3f} ({v['n_pairs']:,} pairs)" for k, v in share.items())]
    Path(args.out).write_text(json.dumps({"stage": args.stage, "split": args.split, "results": out, "macro_target2": macro, "same_position_share": share}, indent=1, ensure_ascii=False))
    txt = "\n".join(lines)
    print(txt)
    if args.md:
        Path(args.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()
