"""Precompute the ESM2 perturbation embeddings of the genes.

Run: source scripts/env.sh && CUDA_VISIBLE_DEVICES=1 python scripts/make_pert_embeddings.py configs/pert_emb/rxrx3_core.yaml
A gene symbol is resolved to the reviewed canonical UniProt sequence. When the symbol is not a primary
UniProt name, the current symbol is looked up through the synonyms of the NCBI gene_info file (for
example C7orf26 to INTS15). A primary name holding several symbols, such as "HSFX1; HSFX2", is looked
up symbol by symbol.
With more than one candidate, the longest sequence is taken, and the first accession in lexicographic
order on a tie.
No candidate at all is an error, unless the config sets `unresolved: mean`, which fills in the mean of
the embeddings that succeeded.
When the config names `label_to_gene` (a csv of sirna and gene_symbol), the labels, which are siRNA
identifiers, are mapped to gene symbols first.
The ESM2 token mean is taken over the residue tokens, without BOS and EOS. A sequence longer than
1,022 aa is split into overlapping windows at the given stride, and the window means are averaged with
weights proportional to the window lengths.
Output: <pert_emb_dir>/<name>.npz with labels, emb[P, 1280], uniprot_entry and resolved_symbol, plus a
.json recording the sources and their hashes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pvil.data.readers import load_wells  # noqa: E402


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_fasta(path: Path) -> dict[str, str]:
    seqs, acc, buf = {}, None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if acc:
                    seqs[acc] = "".join(buf)
                acc, buf = line[1:].split("|")[1], []
            else:
                buf.append(line.strip())
    if acc:
        seqs[acc] = "".join(buf)
    return seqs


def resolve(genes: list[str], geneid_tsv: Path, gene_info: Path, seq_len: dict[str, int],
            allow_unresolved: bool = False) -> pd.DataFrame:
    u = pd.read_csv(geneid_tsv, sep="\t").rename(columns={"Gene Names (primary)": "symbol"})
    rev = u[u.Reviewed == "reviewed"].dropna(subset=["symbol"])
    rev = rev.assign(symbol=rev.symbol.str.split(";")).explode("symbol")
    rev = rev.assign(symbol=rev.symbol.str.strip())
    by_sym = rev.groupby("symbol").Entry.apply(lambda e: sorted(set(e))).to_dict()
    with gzip.open(gene_info, "rt") as f:
        ni = pd.read_csv(f, sep="\t", usecols=["Symbol", "Synonyms"])
    rows = []
    for g in genes:
        cand, via = by_sym.get(g, []), "uniprot_primary"
        if not cand:
            cur = ni.loc[ni.Synonyms.str.split("|").apply(lambda s: g in s), "Symbol"].unique().tolist()
            cand = sorted({e for s in cur for e in by_sym.get(s, [])})
            via = f"ncbi_synonym:{'|'.join(cur)}"
        if not cand:
            if not allow_unresolved:
                raise RuntimeError(f"{g}: no reviewed UniProt candidate ({via})")
            rows.append({"gene": g, "entry": "", "via": "unresolved"})
            continue
        if len(cand) > 1:
            pick = sorted(cand, key=lambda e: (-seq_len[e], e))[0]
            via = f"{via}|tie_longest:{'/'.join(cand)}"
            cand = [pick]
        rows.append({"gene": g, "entry": cand[0], "via": via})
    return pd.DataFrame(rows)


@torch.no_grad()
def embed(seq: str, tok, model, window: int, stride: int, device) -> np.ndarray:
    starts = [0] if len(seq) <= window else list(range(0, len(seq) - window, stride)) + [len(seq) - window]
    acc, tot = 0.0, 0
    for s in starts:
        sub = seq[s:s + window]
        x = tok(sub, return_tensors="pt").to(device)
        h = model(**x).last_hidden_state[0, 1:-1].float()
        assert h.shape[0] == len(sub)
        acc = acc + h.mean(0) * len(sub)
        tot += len(sub)
    return (acc / tot).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = OmegaConf.load(args.config)
    paths = OmegaConf.load(REPO / "configs/paths.yaml")
    wells = load_wells(OmegaConf.load(REPO / cfg.preprocess_config))
    labels = sorted(wells.loc[wells.role == "perturbation", "label"].unique())

    src = {k: Path(v) for k, v in cfg.sources.items()}
    if cfg.get("label_to_gene"):
        l2g_path = REPO / cfg.label_to_gene
        l2g = pd.read_csv(l2g_path).set_index("sirna").gene_symbol
        missing = sorted(set(labels) - set(l2g.index))
        if missing:
            raise RuntimeError(f"{len(missing)} labels are absent from label_to_gene: {missing[:5]}")
        gene_of = {lab: (None if pd.isna(l2g[lab]) else str(l2g[lab])) for lab in labels}
    else:
        l2g_path, gene_of = None, {lab: lab for lab in labels}
    allow_unresolved = cfg.get("unresolved") == "mean"
    if not allow_unresolved and any(g is None for g in gene_of.values()):
        raise RuntimeError("some labels have no gene symbol; set unresolved: mean or complete the mapping")

    seqs = read_fasta(src["uniprot_fasta"])
    genes = sorted({g for g in gene_of.values() if g is not None})
    res = resolve(genes, src["uniprot_geneid_tsv"], src["ncbi_gene_info"], {e: len(q) for e, q in seqs.items()},
                  allow_unresolved=allow_unresolved).set_index("gene")
    res = pd.DataFrame([{"label": lab, "gene": g,
                         "entry": res.entry[g] if g is not None else "",
                         "via": res.via[g] if g is not None else "unresolved:no_symbol"}
                        for lab, g in gene_of.items()])
    ok = res.entry != ""
    res["length"] = res.entry.map(lambda e: len(seqs[e]) if e else 0)

    from transformers import AutoTokenizer, EsmModel

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(cfg.model)
    model = EsmModel.from_pretrained(cfg.model).to(device).eval()
    uniq = {e: embed(seqs[e], tok, model, cfg.window, cfg.stride, device) for e in sorted(set(res.entry[ok]))}
    emb = np.zeros((len(res), next(iter(uniq.values())).shape[0]), dtype=np.float32)
    emb[ok.to_numpy()] = np.stack([uniq[e] for e in res.entry[ok]])
    if (~ok).any():
        emb[~ok.to_numpy()] = emb[ok.to_numpy()].mean(0)

    out = Path(paths.pert_emb_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{cfg.name}.npz", labels=np.array(labels), emb=emb,
             uniprot_entry=res.entry.to_numpy(), via=res.via.to_numpy(),
             gene_symbol=res.gene.fillna("").to_numpy())
    src_hash = {k: sha256(v) for k, v in src.items()}
    if l2g_path is not None:
        src_hash["label_to_gene"] = sha256(l2g_path)
    info = {"name": cfg.name, "model": cfg.model, "window": cfg.window, "stride": cfg.stride,
            "n_genes": len(labels), "n_labels": len(labels), "n_unique_entries": len(uniq), "dim": int(emb.shape[1]),
            "n_windowed": int((res.length > cfg.window).sum()),
            "resolved_via_synonym": res[ok & res.via.str.startswith("ncbi_synonym")].to_dict(orient="records"),
            "tie_longest": res[res.via.str.contains("tie_longest")].to_dict(orient="records"),
            "unresolved_mean": res[~ok].to_dict(orient="records"),
            "label_to_gene": str(cfg.get("label_to_gene")) if l2g_path is not None else None,
            "sources_sha256": src_hash}
    (out / f"{cfg.name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
