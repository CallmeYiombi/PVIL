# PVIL — Paired-View Interventional Learning for Cell Painting

Code for the paper *Not all context is a shortcut: paired-view interventional learning for cross-batch
retrieval in Cell Painting*.

## What is here

| Path | Contents |
| --- | --- |
| `src/pvil/` | Model, views, losses, data pipeline and evaluation code |
| `scripts/` | Data preparation, training, embedding, evaluation, judging, figures and tables |
| `configs/` | One YAML per run, the hyperparameter search spaces and the judging configurations |
| `docs/benchmark_reference_values.md` | Reference values quoted from the benchmark paper (not our measurements) |
| `tests/` | Unit tests (`pytest -q tests/`) |

Images are not redistributed here, and neither are the per-run outputs; the datasets are public and are
listed in the paper's data availability statement.

## Environment

```bash
uv sync --frozen        # or: pip install -r requirements.txt
source scripts/env.sh   # data go to ./data unless PVIL_DATA is set
pytest -q tests/
```

Training used bf16 mixed precision on NVIDIA B200 GPUs.

## Pipeline

```bash
# 1) data: download, segment, cache crops, build perturbation embeddings
python scripts/download_urls.py configs/data/rxrx1.yaml          # also download_jump.py, download_hf.py
python scripts/index_raw.py rxrx1                                # image index the readers use
python scripts/select_val_batch.py rxrx1 jump_cp rxrx3_core      # writes configs/splits/<dataset>.yaml
python scripts/segment.py configs/preprocess/rxrx1.yaml --shard 0/8
python scripts/make_crops.py configs/preprocess/rxrx1.yaml
python scripts/cache_crops.py configs/preprocess/rxrx1.yaml
python scripts/make_pert_embeddings.py configs/pert_emb/rxrx1.yaml

# 2) train one run, then embed and evaluate it
python scripts/train.py configs/HP/trials/pvil11_t3_rxrx1.yaml
python scripts/evaluate.py configs/HP/trials/pvil11_t3_rxrx1.yaml --split val
python scripts/evaluate_cp_scib.py configs/HP/trials/pvil11_t3_rxrx1.yaml --split val
# the held-out batch is opened only with PVIL_OPEN_TEST=1 and a config listed in configs/judge/*.list
# (scripts/embed_heldout.py, then the same evaluate.py and evaluate_cp_scib.py)

# 3) verdicts and reports over the three seeds of a judging config
python scripts/judge_e1.py --config configs/judge/E1_3seed_3ds.yaml --split heldout --out <out>
python scripts/judge_h1.py --config configs/judge/H1_views.yaml --split val --out <out>
python scripts/report_retention.py --config configs/judge/H3_retention.yaml --split heldout --out <out>
python scripts/report_ablation.py --config configs/judge/E1_3seed_3ds.yaml --split heldout --out <out>
python scripts/report_lobo.py --out <out>

# 4) verdicts -> figure and table data -> LaTeX tables and figures
python scripts/build_figdata.py --repo . --heldout <out>/verdict.json ... --out <figdata>
python scripts/render_paper_tables.py --figdata <figdata> --out <tex> --twocolumn
python scripts/make_fig_results.py --figdata <figdata> --out <fig>          # results figure
python scripts/make_fig_images.py --image-config <config> --out <fig>       # input views and batch shift
python scripts/make_fig1_views.py --crop-index 600051 --out <fig>/fig1_views   # reads the crop store
python scripts/make_fig_arch.py <svg> && python scripts/svg2pdf.py <svg> <fig>/pvil_overview.pdf
```

The figure of the model reads the five view images and the outlines that `make_fig1_views.py` writes
to `docs/figures/fig1_views/`, so run that script first; it is the only figure step that needs the
data. Images are not shipped with this repository.

The judging scripts read only stored per-run outputs; nothing is embedded or evaluated inside them.
Harmony picks the GPU when there is one, and its result differs slightly between GPU and CPU.

## Evaluation rules

The test batch of each dataset (JUMP-CP `source_4`, RxRx1 `HEPG2-07`, RxRx3-core plate 4) is sealed:
the loaders refuse it without `allow_test=True`, and it is used only for the final evaluation.
Post-processing is fixed for every method: L2 normalisation, averaging to wells, ZCA-cor sphering
fitted on control wells, then Harmony, with pre- and post-Harmony results both stored. Reported
numbers are means over three seeds with the seed standard deviation. The decision rules, the
non-inferiority margins and the list of runs to open were fixed before the test batches were opened;
the judging scripts recompute them from the stored outputs.

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`).

## Data licences

RxRx1 is CC BY-NC-SA 4.0 and RxRx3-core is covered by the Recursion commercial end-user licence
agreement; no original or derived image from either is redistributed here. The pre-trained weights
used as a trunk or as comparators carry their own terms, stated in the paper.
