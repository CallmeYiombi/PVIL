import gzip
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_pert_embeddings", REPO / "scripts/make_pert_embeddings.py")
mpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mpe)


@pytest.fixture
def refs(tmp_path):
    tsv = tmp_path / "geneid.tsv"
    pd.DataFrame({"Entry": ["P1", "P2", "P3", "P4", "P5", "U1"],
                  "Reviewed": ["reviewed"] * 5 + ["unreviewed"],
                  "Gene Names (primary)": ["AAA", "HSFX1; HSFX2", "TIE", "TIE", "NEWSYM", "PSEUDO"],
                  "GeneID": ["1;", "2;3;", "4;", "4;", "5;", ""]}).to_csv(tsv, sep="\t", index=False)
    info = tmp_path / "gene_info.gz"
    with gzip.open(info, "wt") as f:
        pd.DataFrame({"GeneID": [1, 5], "Symbol": ["AAA", "NEWSYM"],
                      "Synonyms": ["-", "OLDSYM|X"]}).to_csv(f, sep="\t", index=False)
    return tsv, info, {"P1": 10, "P2": 20, "P3": 30, "P4": 50, "P5": 40}


def test_resolve_split_primary_tie_and_synonym(refs):
    tsv, info, lens = refs
    r = mpe.resolve(["AAA", "HSFX2", "TIE", "OLDSYM"], tsv, info, lens).set_index("gene")
    assert r.entry["AAA"] == "P1" and r.via["AAA"] == "uniprot_primary"
    assert r.entry["HSFX2"] == "P2"
    assert r.entry["TIE"] == "P4" and "tie_longest:P3/P4" in r.via["TIE"]
    assert r.entry["OLDSYM"] == "P5" and r.via["OLDSYM"] == "ncbi_synonym:NEWSYM"


def test_resolve_tie_same_length_takes_first_accession(refs):
    tsv, info, lens = refs
    r = mpe.resolve(["TIE"], tsv, info, lens | {"P4": 30})
    assert r.entry[0] == "P3"


def test_resolve_unresolved(refs):
    tsv, info, lens = refs
    with pytest.raises(RuntimeError):
        mpe.resolve(["PSEUDO"], tsv, info, lens)
    r = mpe.resolve(["PSEUDO"], tsv, info, lens, allow_unresolved=True)
    assert r.entry[0] == "" and r.via[0] == "unresolved"


def test_rxrx1_mapping_table():
    m = pd.read_csv(REPO / "configs/pert_emb/rxrx1_sirna_gene.csv")
    assert m.sirna.is_unique and len(m) == 1108
    assert set(m.source) == {"IMPA", "ThermoFisher"}
    assert m.gene_symbol.isna().sum() == 2
