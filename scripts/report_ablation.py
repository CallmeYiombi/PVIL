"""Report of the L_ccie ablation over three seeds; reported only, and not part of any verdict or model
selection.

Run: python scripts/report_ablation.py --split val --out results/E1abl/report_val
  For all three datasets, pass --config configs/judge/E1_3seed_3ds.yaml; the datasets are those of the config.
As registered, the report gives per dataset the difference `pvil11` minus `pvil11_noview` at matched
seeds in the post-Harmony judged R@10 (the TARGET2 set on the JUMP-CP validation batch), as the
  mean over three seeds with its standard deviation, the 95% interval from the same hierarchical
  bootstrap as the main verdict (judge_e1.hier_boot, with the same rng entropy), and the mAP difference.
The reading was fixed in advance: a lower bound above 0 means L_ccie contributes to the gain, an
interval containing 0 means no contribution is established, and an upper bound below 0 means it hurts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _mod(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


J = _mod("judge_e1")
DEFAULT_CONFIG = "configs/judge/E1_3seed.yaml"


def abl_runs(ds: str) -> list[str]:
    """The path of an ablation run; the rule is the same for every dataset."""
    return [f"E1abl/pvil11_noview/{ds}/seed{s}" for s in (0, 1, 2)]


def label(ci) -> str:
    if ci[0] > 0:
        return "L_ccie contributes to the gain"
    if ci[1] < 0:
        return "it hurts"
    return "no contribution established"


def report(config: str, split: str, out: str) -> tuple[dict, list[str]]:
    """Return (the results per dataset, the lines of summary.md), in the dataset order of the config."""
    cfg = J.load_config(config)
    seeds, bs = list(cfg["seeds"]), cfg["bootstrap"]
    t2 = J._load_module("diag_jump_target2").target2_flags() if split == "val" else None
    cmd = f"--split {split} --out {out}" + ("" if config == DEFAULT_CONFIG else f" --config {config}")
    res, lines = {}, [f"# L_ccie ablation ({split}, P-strict)", "",
                      f"`python scripts/report_ablation.py {cmd}`. Reported only, and not part of any verdict or "
                      "model selection. The difference is `pvil11` minus `pvil11_noview`, after Harmony. "
                      f"The interval comes from the same hierarchical bootstrap as the main verdict, "
                      f"{bs['n_boot']} resamples at rng_seed {bs['rng_seed']}.", "",
                      "| dataset | R@10 pvil11 | R@10 noview | diff R@10 (matched-seed mean +/- SD) | 95% CI | reading | diff mAP | mAP 95% CI |",
                      "|---|---|---|---|---|---|---|---|"]
    for ds in cfg["datasets"]:
        runs = {"pvil11": J.load_method(cfg["runs"][ds][cfg["pvil"]], ds, seeds, split),
                "noview": J.load_method(abl_runs(ds), ds, seeds, split)}
        if any(v is None for v in runs.values()):
            res[ds] = "incomplete"
            lines.append(f"| {ds} | incomplete | | | | | | |")
            continue
        sel = (lambda s: s[t2.reindex(s.index).to_numpy(dtype=bool)]) if (ds == "jump_cp" and t2 is not None) else (lambda s: s)
        out = {}
        for key, metric, pick in (("r10", "r10", lambda x: sel(x["post_harmony"]["r10"])),
                                  ("map", "map", lambda x: x["post_harmony"]["map"])):
            X, _ = J.unit_matrix({m: [pick(x) for x in rr] for m, rr in runs.items()}, f"{ds} {key}")
            pt = {m: J.point(A) for m, A in X.items()}
            boot = J.hier_boot(X, int(bs["n_boot"]), [int(bs["rng_seed"]), J.DATASET_ID[ds], J.METRIC_ID[metric]])
            ci = J.sup_ci(boot, pt, "pvil11", "noview", float(bs["ci"]))
            per_seed = [float(pick(p).mean() - pick(n).mean()) for p, n in zip(runs["pvil11"], runs["noview"])]
            out[key] = {"pvil11": pt["pvil11"], "noview": pt["noview"], "diff": ci["diff"], "ci": ci["ci"],
                        "per_seed_diff": per_seed, "per_seed_sd": float(np.std(per_seed, ddof=1))}
        out["label"] = label(out["r10"]["ci"])
        res[ds] = out
        r, m = out["r10"], out["map"]
        lines.append(f"| {ds} | {r['pvil11']:.4f} | {r['noview']:.4f} | {np.mean(r['per_seed_diff']):+.4f} ± {r['per_seed_sd']:.4f} "
                     f"| [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {out['label']} | {m['diff']:+.4f} "
                     f"| [{m['ci'][0]:+.4f}, {m['ci'][1]:+.4f}] |")
    return res, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--split", choices=["val", "heldout"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, lines = report(a.config, a.split, a.out)
    o = REPO / a.out
    o.mkdir(parents=True, exist_ok=True)
    (o / "ablation.json").write_text(json.dumps(J.jsonable(res), indent=1, ensure_ascii=False) + "\n")
    (o / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
