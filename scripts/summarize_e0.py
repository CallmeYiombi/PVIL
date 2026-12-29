"""Benchmark reproduction (E0): published values against ours, post-Harmony.

Run: python scripts/summarize_e0.py
Reads results/E0/dino_<view>/<dataset>/seed0; writes results/E0/repro.json and results/E0/summary.md.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
E0 = REPO / "results/E0"
DATASETS = ("rxrx1", "rxrx3_core", "jump_cp")
VIEWS = ("C", "S", "CD", "SD")
METRICS = ("R@1", "R@10", "mAP", "CP r")
REF = {
    "rxrx1": {"R@1": {"C": 0.552, "CD": 0.519, "S": 0.137, "SD": 0.154},
              "R@10": {"C": 0.742, "CD": 0.716, "S": 0.322, "SD": 0.368},
              "mAP": {"C": 0.756, "CD": 0.773, "S": 0.251, "SD": 0.209},
              "CP r": {"C": 0.487, "CD": 0.484, "S": 0.409, "SD": 0.521}},
    "rxrx3_core": {"R@1": {"C": 0.075, "CD": 0.071, "S": 0.025, "SD": 0.023},
                   "R@10": {"C": 0.296, "CD": 0.302, "S": 0.123, "SD": 0.131},
                   "mAP": {"C": 0.626, "CD": 0.611, "S": 0.469, "SD": 0.484},
                   "CP r": {"C": 0.217, "CD": 0.215, "S": 0.283, "SD": 0.302}},
    "jump_cp": {"R@1": {"C": 0.054, "CD": 0.051, "S": 0.029, "SD": 0.034},
                "R@10": {"C": 0.156, "CD": 0.158, "S": 0.108, "SD": 0.130},
                "mAP": {"C": 0.276, "CD": 0.263, "S": 0.225, "SD": 0.243},
                "CP r": {"C": 0.278, "CD": 0.263, "S": 0.332, "SD": 0.322}},
}


def ours(ds: str, view: str) -> dict[str, float]:
    d = E0 / f"dino_{view.lower()}" / ds / "seed0"
    m = json.loads((d / "metrics.json").read_text())["metrics"]["post_harmony"]
    cp = json.loads((d / "metrics_cp_scib.json").read_text())["cp_prediction"]["post_harmony"]["median_r"]
    return {"R@1": m["recall"]["R@1"], "R@10": m["recall"]["R@10"], "mAP": m["replicate_map"]["mAP"], "CP r": cp}


def main() -> None:
    rows = []
    for ds in DATASETS:
        for view in VIEWS:
            got = ours(ds, view)
            for metric in METRICS:
                ref, val = REF[ds][metric][view], float(f"{got[metric]:.3f}")
                rows.append({"dataset": ds, "view": view, "metric": metric, "paper": ref, "ours": val,
                             "diff": round(val - ref, 3)})
    (E0 / "repro.json").write_text(json.dumps(rows, indent=1) + "\n")
    lines = ["# Benchmark reproduction (DINOv3 ViT-B/16, seed 0, protocol P-orig, post-Harmony)", "",
             "Written by `scripts/summarize_e0.py`.", "",
             "| Dataset | View | Metric | Published | Ours | Difference |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['dataset']} | {r['view']} | {r['metric']} | {r['paper']:.3f} | {r['ours']:.3f} | {r['diff']:+.3f} |"
              for r in rows]
    (E0 / "summary.md").write_text("\n".join(lines) + "\n")
    print("wrote", E0 / "summary.md")


if __name__ == "__main__":
    main()
