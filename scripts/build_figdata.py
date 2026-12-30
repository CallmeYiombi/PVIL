"""Collect the numbers of the paper's tables and figures into JSON files, one per table or figure.

Every value is read from results/; none is typed by hand. paper/README.md has the full command.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

METHOD_INFO = {
    "pvil11": ("PVIL (ours)", "Proposed", 0),
    "A1-C": ("A1-C", "Control (same backbone)", 1),
    "B2": ("B2 view mixing", "Alternative explanations", 2),
    "B4": ("B4 conditional adversarial", "Alternative explanations", 3),
    "C1": ("C1 DANN", "General domain generalization", 4),
    "C2": ("C2 Deep CORAL", "General domain generalization", 5),
    "OpenPhenom-C": ("OpenPhenom-C", "Published backbones (same recipe)", 6),
    "SubCell-C": ("SubCell-C", "Published backbones (same recipe)", 7),
    "OpenPhenom-frozen": ("OpenPhenom frozen", "Reference (no training)", 8),
    "SubCell-frozen": ("SubCell frozen", "Reference (no training)", 9),
}
REPO_CFG_JUDGE = "configs/judge/E1_3seed_3ds.yaml"

DS_NAME = {"rxrx1": "RxRx1", "jump_cp": "JUMP-CP", "rxrx3_core": "RxRx3-core"}
T1_FIELDS = ("r10", "r10_noexp", "r1", "map", "cp", "bio", "batch", "r10_pre")
RXRX3_NULLS = (
    ("exp_onehot", "experiment one-hot", 20, ("r10",)),
    ("twin_onehot", "experiment-pair one-hot", 21, ("r10_noexp",)),
    ("random", "random", 22, ("r10", "r10_noexp")),
)


def jload(p: Path):
    return json.loads(Path(p).read_text())


def num(x, nd=4):
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    return round(float(x), nd)


def mean_sd(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None
    return m, sd


def write(out: Path, name: str, rows: list[dict], inputs: list[str], note: str | None = None):
    meta = [{"label": "Input", "value": "\n".join(inputs)}]
    if note:
        meta.append({"label": "Note", "value": note})
    (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, indent=1))
    print(f"{name}: {len(rows)} rows")


def scib_cp(run_dir: Path, split: str):
    f = run_dir / ("metrics_cp_scib.json" if split == "heldout" else "metrics_cp_scib_val.json")
    if not f.exists():
        return {}
    d = jload(f)
    out = {}
    try:
        out["batch"] = d["scib"]["post_harmony"]["batch"]
        out["bio"] = d["scib"]["post_harmony"]["bio"]
    except (KeyError, TypeError):
        pass
    try:
        out["cp"] = d["cp_prediction"]["post_harmony"]["median_r"]
    except (KeyError, TypeError):
        pass
    return out


def recall(run_dir: Path, split: str, key: str):
    f = run_dir / ("metrics.json" if split == "heldout" else "metrics_val.json")
    if not f.exists():
        return None
    d = jload(f)
    assert d.get("eval_split", split) == split, f
    return d["metrics"]["post_harmony"]["recall"].get(key)


def build(repo: Path, heldout: Path, ablation: Path, out: Path, batchkey: Path | None = None, retention: Path | None = None, h1: Path | None = None,
          harmony: Path | None = None, jump_layout: Path | None = None):
    res = repo / "results"
    ho = jload(heldout)
    inputs_ho = [str(heldout)]

    v = ho["verdict"]
    DSS = tuple(d for d in DS_NAME if d in v["datasets"])
    bk = jload(batchkey) if batchkey and batchkey.exists() else None
    rows = []
    for item, key in (("H2", "h2"), ("secondary claim", "second_claim"), ("target", "goal")):
        top = v["H2" if key == "h2" else key]
        r = {"item": item, "overall": top["label"]}
        for ds in DSS:
            dv = v["datasets"][ds][key]
            ok = dv["ok"] if "ok" in dv else (dv["sota"] and all(dv["noninferiority"].values()))
            r[ds] = "met" if ok else "not met"
        rows.append(r)
    rows.append({"item": "strongest baseline", "overall": "",
                 **{ds: v["datasets"][ds]["strongest"] for ds in DSS}})
    rows.append({"item": "strongest published backbone", "overall": "",
                 **{ds: v["datasets"][ds]["sota_strongest"] for ds in DSS}})
    write(out, "verdict", rows, inputs_ho, "Held-out batch, P-strict.")

    rows = []
    for ds in DSS:
        rep = ho["report"][ds]
        bkt = (bk or {}).get("table", {}) if ds == "rxrx3_core" else {}
        for m, t in rep["table"].items():
            name, group, order = METHOD_INFO[m]
            dirs = [res / x["dir"] for x in rep["inputs"][m]]
            r1 = mean_sd([recall(d, "heldout", "R@1") for d in dirs])
            batch = mean_sd([scib_cp(d, "heldout").get("batch") for d in dirs])
            rows.append({
                "key": f"{ds}|{m}", "dataset": DS_NAME[ds], "method": name, "group": group, "order": order,
                "n_seeds": len(t["r10"]["seeds"]),
                "r10": num(t["r10"]["mean"]), "r10_sd": num(t["r10"]["sd"]),
                "r1": num(r1[0]), "r1_sd": num(r1[1]),
                "map": num(t["map"]["mean"]), "map_sd": num(t["map"]["sd"]),
                "cp": num(t["cp"]["mean"]) if t.get("cp") else None, "cp_sd": num(t["cp"]["sd"]) if t.get("cp") else None,
                "bio": num(t["bio"]["mean"]) if t.get("bio") else None, "bio_sd": num(t["bio"]["sd"]) if t.get("bio") else None,
                "batch": num(batch[0]), "batch_sd": num(batch[1]),
                "r10_noexp": num(bkt[m]["post_R@10_no_same_exp"]["mean"]) if m in bkt else None,
                "r10_noexp_sd": num(bkt[m]["post_R@10_no_same_exp"]["sd"]) if m in bkt else None,
                "r10_pre": num(t["r10_pre"]["mean"]), "r10_pre_sd": num(t["r10_pre"]["sd"]),
            })
        for m, ref in rep.get("reference", {}).items():
            name, group, order = METHOD_INFO[m]
            d = res / ref["dir"]
            sc = scib_cp(d, "heldout")
            rows.append({"key": f"{ds}|{m}", "dataset": DS_NAME[ds], "method": name, "group": group, "order": order,
                         "n_seeds": 1, "r10": num(ref["r10"]), "r10_sd": None, "r1": num(recall(d, "heldout", "R@1")), "r1_sd": None,
                         "map": num(ref["map"]), "map_sd": None, "cp": num(ref.get("cp")), "cp_sd": None,
                         "bio": num(sc.get("bio")), "bio_sd": None, "batch": num(sc.get("batch")), "batch_sd": None,
                         "r10_pre": None, "r10_pre_sd": None})
    empty = {**{f: None for f in T1_FIELDS}, **{f + "_sd": None for f in T1_FIELDS}}
    nl = (bk or {}).get("nulls", {})
    null_src = {"exp_onehot": {"r10": nl.get("exp_id_R@10")},
                "twin_onehot": {"r10_noexp": nl.get("twin_id_R@10_no_same_exp")},
                "random": {"r10": nl.get("random_R@10"), "r10_noexp": nl.get("random_R@10_no_same_exp")}}
    for key, name, order, cols in RXRX3_NULLS:
        got = {}
        for f, x in null_src[key].items():
            if isinstance(x, (list, tuple)):
                got[f], got[f + "_sd"] = num(x[0]), num(x[1])
            elif x is not None:
                got[f] = num(x)
        rows.append({"key": f"rxrx3_core|{key}", "dataset": DS_NAME["rxrx3_core"], "method": name,
                     "group": "Null baselines (no gene information)", "order": order, "n_seeds": 0, **empty, **got,
                     "na": ",".join(f for f in T1_FIELDS if f not in cols)})
    write(out, "main_table", rows, inputs_ho + ["results/<run>/metrics.json (R@1)", "results/<run>/metrics_cp_scib.json (scIB Batch)"]
          + ([str(batchkey)] if bk else []),
          "Three-seed mean and SD (ddof 1), post-Harmony. CP r of RxRx1 is reported, not judged. Reference rows have one seed.")

    rows = []
    for ds in DSS:
        ev, rep = ho["evidence"][ds], ho["report"][ds]
        strongest, sota = v["datasets"][ds]["strongest"], v["datasets"][ds]["sota_strongest"]
        for m, s in ev["sup"].items():
            role = []
            if m == "A1-C":
                role.append("control")
            if m == strongest:
                role.append("strongest baseline")
            if m == sota:
                role.append("strongest published backbone")
            w = rep["wilcoxon"].get(m, {})
            rows.append({"key": f"{ds}|{m}", "dataset": DS_NAME[ds], "comparator": METHOD_INFO[m][0], "order": METHOD_INFO[m][2],
                         "role": "; ".join(role), "diff": num(s["diff"]), "lo": num(s["ci"][0]), "hi": num(s["ci"][1]),
                         "superior": "yes" if s["ci"][0] > 0 else "no",
                         "ni_upper": num(ev["ni_r10"][m]["upper"]),
                         "p_holm": w.get("p_holm"), "n_up": w.get("n_up"), "n_down": w.get("n_down"), "n_tie": w.get("n_tie")})
    write(out, "delta_r10", rows, inputs_ho, "PVIL minus the comparator on the judged R@10; hierarchical bootstrap, two-sided 95% CI.")

    rows = []
    d_cfg = ho["settings"]["delta"]
    for ds in DSS:
        ev = ho["evidence"][ds]
        judged_cp = ho["settings"]["cp_r_judged"][ds]
        for met, key, delta in (("mAP", "ni_map", d_cfg["map"]), ("CP r", "ni_cp", d_cfg["cp_r"])):
            e = ev[key]["A1-C"]
            rows.append({"key": f"{ds}|{met}", "dataset": DS_NAME[ds], "metric": met, "diff_base_minus_pvil": num(e["diff"]),
                         "upper": num(e["upper"]), "delta": delta,
                         "result": ("not judged" if (met == "CP r" and not judged_cp) else ("met" if e["upper"] < delta else "not met"))})
        bio = ev["bio"]["diff"]
        rows.append({"key": f"{ds}|scIB Bio", "dataset": DS_NAME[ds], "metric": "scIB Bio", "diff_base_minus_pvil": num(bio),
                     "upper": None, "delta": d_cfg["scib_bio"], "result": "met" if bio < d_cfg["scib_bio"] else "not met"})
    write(out, "noninferiority", rows, inputs_ho, "Control minus PVIL; non-inferior when the one-sided 95% upper bound is below delta. scIB Bio is a difference of seed means.")

    vp = res / "E1judge/val_3ds/verdict.json"
    vp = vp if vp.exists() else res / "E1judge/val/verdict.json"
    val = jload(vp)
    rows = []
    for ds in DSS:
        for m, t in ho["report"][ds]["table"].items():
            tv = (val["report"].get(ds) or {"table": {}})["table"].get(m)
            rows.append({"key": f"{ds}|{m}", "dataset": DS_NAME[ds], "method": METHOD_INFO[m][0], "order": METHOD_INFO[m][2],
                         "r10_val": num(tv["r10"]["mean"]) if tv else None, "r10_test": num(t["r10"]["mean"])})
    write(out, "val_vs_test", rows, inputs_ho + [str(vp)],
          "Three-seed mean, post-Harmony. On JUMP-CP the validation query set is TARGET2 only.")

    rows = []
    for ds in ("rxrx1", "jump_cp", "rxrx3_core"):
        for view in ("C", "N", "S", "CD", "SD"):
            r10s, maps = [], []
            for s in (0, 1, 2):
                base = res / f"E2/a1_n/{ds}/seed{s}"
                f = base / ("metrics_val.json" if view == "N" else f"metrics_val_in{view}.json")
                d = jload(f)
                assert d["postprocess"].get("pca_dim") is None, f
                assert d.get("input_view", view) == view, f
                m = d["metrics"]["post_harmony"]
                r10s.append(m["recall"]["R@10"])
                maps.append(m["replicate_map"]["mAP"])
            a, b = mean_sd(r10s), mean_sd(maps)
            rows.append({"key": f"{ds}|{view}", "dataset": DS_NAME[ds], "input_view": view, "r10": num(a[0]), "r10_sd": num(a[1]),
                         "map": num(b[0]), "map_sd": num(b[1]), "n_seeds": 3})
    write(out, "e2_views", rows, ["results/E2/a1_n/<ds>/seed{0,1,2}/metrics_val_in{C,S,CD,SD}.json",
                                  "results/E2/a1_n/<ds>/seed{0,1,2}/metrics_val.json"],
          "Model trained on the N view, evaluated with each input view. Validation batch, post-Harmony, three seeds.")

    jc = yaml.safe_load((repo / REPO_CFG_JUDGE).read_text(encoding="utf-8"))
    rows = []
    for ds in DSS:
        runs = jc["runs"][ds]["pvil11"]
        alphas = sorted({float(f.name.split("alpha")[1][:-5])
                         for rel in runs for f in (res / rel).glob("metrics_val_alpha*.json")} | {1.0})
        for al in alphas:
            r10s, maps, miss = [], [], 0
            for rel in runs:
                f = res / rel / ("metrics_val.json" if al == 1.0 else f"metrics_val_alpha{al:g}.json")
                if not f.exists():
                    miss += 1
                    continue
                d = jload(f)
                assert d["postprocess"].get("pca_dim") is None, f
                assert d.get("eval_split") == "val", f
                m = d["metrics"]["post_harmony"]
                r10s.append(m["recall"]["R@10"])
                maps.append(m["replicate_map"]["mAP"])
            if not r10s:
                continue
            a, b = mean_sd(r10s), mean_sd(maps)
            rows.append({"key": f"{ds}|{al:g}", "dataset": DS_NAME[ds], "alpha": al, "r10": num(a[0]), "r10_sd": num(a[1]),
                         "map": num(b[0]), "map_sd": num(b[1]), "n_seeds": len(r10s), "missing": miss})
    if rows:
        write(out, "alpha", rows, ["results/<pvil11 run>/metrics_val_alpha<α>.json",
                                   "results/<pvil11 run>/metrics_val.json (α = 1)"],
              "Retrieval embedding [z_c ; alpha z_n] at inference. Validation batch, post-Harmony, three seeds. Reported only.")

    if harmony and harmony.exists():
        hs = jload(harmony)
        per = {}
        for info in hs["runs"].values():
            per.setdefault((info["dataset"], info["method"]), []).append(info)
        rows = []
        for (ds, meth), infos in per.items():
            rows.append({"key": f"{ds}|{meth}", "dataset": DS_NAME.get(ds, ds), "method": METHOD_INFO.get(meth, (meth,))[0],
                         "n_runs": len(infos), "r10": num(sum(i["stored"] for i in infos) / len(infos)),
                         "sd_mean": num(sum(i["sd"] for i in infos) / len(infos)),
                         "max_abs_dev": num(max(i["max_abs_dev"] for i in infos)),
                         "order": METHOD_INFO.get(meth, (meth, "", 99))[2] if meth in METHOD_INFO else 99})
        write(out, "harmony_sens", rows, [str(harmony)],
              "Reported only.")

    if jump_layout and jump_layout.exists():
        jl = jload(jump_layout)
        rows = [{"key": m, "method": METHOD_INFO.get(m, (m,))[0], "hit": num(v["hit"]),
                 "hit_samelayout": num(v["hit_samelayout"]), "hit_other": num(v["hit_other"]),
                 "only_samelayout": num(v["only_samelayout"]),
                 "order": METHOD_INFO.get(m, (m, "", 99))[2] if m in METHOD_INFO else 99}
                for m, v in jl["macro_target2"].items()]
        write(out, "jump_layout", rows, [str(jump_layout)],
              "TARGET2 queries, macro R@10, three seeds. Reported only.")
        rows = [{"key": k, "group": k, "same_position": num(v["same_pos_frac"], 3), "n_pairs": int(v["n_pairs"])}
                for k, v in jl["same_position_share"].items()]
        write(out, "jump_layout_share", rows, [str(jump_layout)],
              "Share of cross-source well pairs at the same plate position.")

    ab = jload(ablation)
    rows = []
    for ds in DSS:
        a = ab.get(ds)
        if isinstance(a, dict):
            rows.append({"key": ds, "dataset": DS_NAME[ds], "status": "done", "r10_pvil": num(a["r10"]["pvil11"]),
                         "r10_noview": num(a["r10"]["noview"]), "diff": num(a["r10"]["diff"]), "lo": num(a["r10"]["ci"][0]),
                         "hi": num(a["r10"]["ci"][1]), "seed_sd": num(a["r10"]["per_seed_sd"]),
                         "map_diff": num(a["map"]["diff"]), "map_lo": num(a["map"]["ci"][0]), "map_hi": num(a["map"]["ci"][1])})
        else:
            rows.append({"key": ds, "dataset": DS_NAME[ds], "status": "pending", "r10_pvil": None, "r10_noview": None, "diff": None,
                         "lo": None, "hi": None, "seed_sd": None, "map_diff": None, "map_lo": None, "map_hi": None})
    write(out, "ablation", rows, [str(ablation)], "PVIL minus PVIL without L_ccie, post-Harmony, three paired seeds. Reported only.")

    if h1 and h1.exists():
        j = jload(h1)
        rows = []
        for ds, e in j["evidence"].items():
            rep_ds = j["report"].get(ds) or {}
            if "missing" in e:
                rows.append({"key": ds, "dataset": DS_NAME[ds], "status": "incomplete",
                             **{k: None for k in ("g_a", "lo", "hi", "g_w", "w_lo", "w_hi", "r_dens_r10", "r_dens_map")},
                             "met": None})
                continue
            rd = rep_ds.get("r_dens") or {}
            rows.append({"key": ds, "dataset": DS_NAME[ds], "status": "done",
                         "g_a": num(e["r10"]["diff"]), "lo": num(e["r10"]["ci"][0]), "hi": num(e["r10"]["ci"][1]),
                         "met": "met" if e["r10"]["met"] else "not met",
                         "g_w": num(e["map"]["diff"]), "w_lo": num(e["map"]["ci"][0]), "w_hi": num(e["map"]["ci"][1]),
                         "r_dens_r10": num(rd.get("r10"), 3), "r_dens_map": num(rd.get("map"), 3)})
        write(out, "h1", rows, [str(h1)],
              "Validation batch, post-Harmony, three seeds.")

    if retention and retention.exists():
        rt = jload(retention)
        rows = []
        for ds, e in rt["evidence"].items():
            rows.append({"key": ds, "dataset": DS_NAME[ds], "criterion1": num(e["criterion1"]["value"]),
                         "criterion1_backbone": e["criterion1"]["backbone"], "criterion2": num(e["criterion2"]),
                         "rho_a": num(e["pvil"]["rho_a"]), "lo": num(e["pvil"]["ci"][0]), "hi": num(e["pvil"]["ci"][1]),
                         "over_criterion1": "yes" if e["vs_criterion1"] else "no",
                         "vs_control": num(e["vs_control"]["diff"]), "vs_control_lo": num(e["vs_control"]["ci"][0]),
                         "vs_control_hi": num(e["vs_control"]["ci"][1]),
                         "result": rt["verdict"]["datasets"][ds]})
        write(out, "retention", rows, [str(retention)],
              "rho_a = R@10(S) / R@10(C), post-Harmony, mean of the three per-seed ratios.")
        rows = []
        for ds, rep in rt["report"].items():
            for view in rt["settings"]["report_views"]:
                for m, t in rep["table"][view]["post_harmony"].items():
                    if m not in METHOD_INFO:
                        continue
                    d_ = (rep["delta"][view].get(m) or {}) if view == rt["settings"]["judged_view"] else {}
                    rows.append({"key": f"{ds}|{view}|{m}", "dataset": DS_NAME[ds], "input_view": view,
                                 "method": METHOD_INFO[m][0], "order": METHOD_INFO[m][2],
                                 "rho_a": num(t["rho_a"]["mean"]), "rho_a_sd": num(t["rho_a"]["sd"]),
                                 "rho_w": num(t["rho_w"]["mean"]), "rho_w_sd": num(t["rho_w"]["sd"]),
                                 "r10_C": num(t["r10_C"]["mean"]), "r10_view": num(t[f"r10_{view}"]["mean"]),
                                 "pvil_minus": num(d_["rho_a"]["diff"]) if d_ else None,
                                 "pvil_minus_lo": num(d_["rho_a"]["ci"][0]) if d_ else None,
                                 "pvil_minus_hi": num(d_["rho_a"]["ci"][1]) if d_ else None})
        write(out, "retention_methods", rows, [str(retention)],
              "Retention per method, post-Harmony, three seeds.")

    rows = [{**r, "key": f"{r['dataset']}|{r['view']}|{r['metric']}", "dataset": DS_NAME[r["dataset"]]}
            for r in jload(res / "E0/repro.json")]
    write(out, "e0_repro", rows, ["results/E0/repro.json"],
          "Published benchmark values against ours (one seed, P-orig, PCA 50).")

    dg = {"runs": [dict(r, run=r["name"]) for r in bk["runs"] if r.get("done")], "nulls": bk["nulls"]}
    rows = []
    for r in dg["runs"]:
        rows.append({"key": r["run"], "kind": "trained model", "label": r["run"], "r10_standard": num(r["post_R@10_std"]),
                     "r10_no_same_exp": num(r["post_R@10_no_same_exp"])})
    rows.append({"key": "exp_onehot", "kind": "label-only baseline", "label": "experiment one-hot",
                 "r10_standard": num(dg["nulls"]["exp_id_R@10"][0]), "r10_no_same_exp": None})
    rows.append({"key": "twin_onehot", "kind": "label-only baseline", "label": "experiment-pair one-hot",
                 "r10_standard": None, "r10_no_same_exp": num(dg["nulls"]["twin_id_R@10_no_same_exp"][0])})
    rows.append({"key": "random", "kind": "random", "label": "random", "r10_standard": num(dg["nulls"]["random_R@10"]),
                 "r10_no_same_exp": None})
    pm = (bk or {}).get("pvil_minus") or {}   # PVIL minus the method, same-experiment-excluded R@10
    for m, t in ((bk or {}).get("table") or {}).items():
        d_ = pm.get(m)
        rows.append({"key": f"mean|{m}", "kind": "trained model (three-seed mean)", "label": METHOD_INFO[m][0],
                     "r10_standard": num(t["post_R@10_std"]["mean"]), "r10_standard_sd": num(t["post_R@10_std"]["sd"]),
                     "r10_no_same_exp": num(t["post_R@10_no_same_exp"]["mean"]),
                     "r10_no_same_exp_sd": num(t["post_R@10_no_same_exp"]["sd"]),
                     "first_hit_same_exp": num(t["post_first_hit_same_exp"]["mean"]),
                     "first_hit_same_exp_sd": num(t["post_first_hit_same_exp"]["sd"]),
                     "noexp_pvil_minus": num(d_["diff"]) if d_ else None,
                     "noexp_pvil_minus_lo": num(d_["ci"][0]) if d_ else None,
                     "noexp_pvil_minus_hi": num(d_["ci"][1]) if d_ else None})
    write(out, "rxrx3_defect", rows, [str(batchkey)],
          "Post-Harmony R@10 on the standard gallery and without the wells of the same experiment.")

    rows = []
    for ds in DSS:
        for m, lst in ho["report"][ds]["inputs"].items():
            ts = []
            for x in lst:
                f = res / x["dir"] / "timing.json"
                if f.exists():
                    ts.append(jload(f).get("gpu_hours_T"))
            a = mean_sd(ts)
            rows.append({"key": f"{ds}|{m}", "dataset": DS_NAME[ds], "method": METHOD_INFO[m][0], "order": METHOD_INFO[m][2],
                         "T_mean": num(a[0], 2), "T_sd": num(a[1], 2), "n": len([t for t in ts if t is not None])})
    write(out, "compute", rows, ["results/<run>/timing.json (gpu_hours_T)"], "GPU-hours per run, an upper bound measured on a shared GPU.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--ablation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batchkey", type=Path, required=True)
    ap.add_argument("--retention", type=Path, default=None)
    ap.add_argument("--h1", type=Path, default=None)
    ap.add_argument("--harmony", type=Path, default=None)
    ap.add_argument("--jump-layout", type=Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    build(a.repo, a.heldout, a.ablation, a.out, a.batchkey, a.retention, a.h1, a.harmony, a.jump_layout)
