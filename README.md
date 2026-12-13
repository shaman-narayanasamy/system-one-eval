# system-one-eval

Code of the study "Benchmarking hosted and local System One models on regulated and sensitive
text". The data (raw model outputs, the article datasets and the human marks) are on Zenodo,
https://doi.org/10.5281/zenodo.25160263 (CC BY 4.0; contents in `DEPOSIT.md`); the supplementary
tables are published with the paper.
The repository holds no data: every report and table is rebuilt by the code into `results/` and
`supplementary/`, which git ignores.

Eight systems answer identical items with identical frozen questions, every item twice: hosted Jev
and seven open System One models run locally.

| system | where it ran | size | version or revision |
|---|---|---|---|
| Jev (TypeSafe) | hosted API | not disclosed | `jev-1.13.0` |
| Decider v1.1 (Perplexity) | one A100 80 GB | 27B | `3b45dead91df` |
| InnerJev-27B | one A100 80 GB | 27B | `3f229c41d97e` |
| Clef (Cloudflare) | one A100 80 GB | 27B | `2f3de3dd85f3` |
| Clef-flash (Cloudflare) | one A100 80 GB | 9B | `17f0b0ad64ef` |
| Bespoke-Nimble-9B | one A100 80 GB | 9B | `bd792f44ec8e` |
| laya-mlx | Apple Silicon laptop | 0.4B | laya-mlx 0.2.0 |
| GLiNER2.5-Decide (Fastino) | one A100 80 GB | 0.3B | `5a7adf72a23b` |

The seven open models are Apache 2.0. Makers, base models and release dates:
`supplementary/table-S3-systems.csv` (written by `make_supplementary.py`); pinned weights and serving stacks: `models/MODELS.md`.

13 core data sets, 29,357 items, of which 27,740 carry a yes/no gold label and are scored: US tax
statutes (SARA), NDA clauses (ContractNLI), biomedical abstracts (PubMedQA), prompt injections, FDA
recalls of 2026, central-bank communication (two tasks), privacy policies (four tasks), insurance
coverage and drug-effect sentences (PHEE). Three sets of research articles are controls for
memorisation and stay out of the means: `epmc2026` (PubMed post-base in the paper; 323 scored items,
first published 2026-09-11 to 09-26), `epmc2026_sn` (PubMed human-reviewed; 52 articles with a
human-reviewed answer key) and `epmc2026b` (PubMed post-SOM; 67 items from articles first published
2026-10-06 to 10-10, after the release of all eight systems). Sources, splits, licences and label
counts: `DATA.md` and `supplementary/table-S1-datasets.csv` (written by `make_supplementary.py`).

## Headline

From `results/factsheet.md`, which `factsheet.py` writes (every number is read from the result
tables). AUROC is the separation of true from false items; 0.5 is chance.

| system | mean AUROC over the 13 core sets | pooled difference to Jev [95% CI] | sets inside ±0.05 |
|---|---|---|---|
| Jev (hosted) | 0.928 | | |
| Decider 27B | 0.930 | +0.001 [-0.012, +0.013] | 10 of 13 |
| InnerJev 27B | 0.924 | -0.005 [-0.016, +0.006] | 10 of 13 |
| Clef 27B | 0.907 | -0.019 [-0.037, -0.001] | 10 of 13 |
| Clef-flash 9B | 0.894 | -0.023 [-0.047, +0.001] | 9 of 13 |
| Nimble 9B | 0.896 | -0.028 [-0.046, -0.009] | 7 of 13 |
| laya-mlx 0.4B | 0.691 | -0.230 [-0.306, -0.153] | 0 of 13 |
| GLiNER2.5-Decide 0.3B | 0.629 | -0.297 [-0.419, -0.175] | 0 of 13 |

- Repeatability over two identical passes: hosted Jev changed 314 of 29,738 labels (1.06%); the
  seven local models changed none.
- Speed on one A100 80 GB at batch size 1: median 0.053 to 0.059 s per item for the 9B models and
  0.101 to 0.110 s for the 27B models; hosted Jev 0.242 s client latency, network included.
- Articles published 2026-10-06 to 10-10, after the release of all eight systems (`epmc2026b`, 66
  scored items): Jev and the five open models of 9B or more rank every yes/no pair correctly.

Per-set values with intervals: `results/report-eight.md` and `supplementary/table-S8-per-set-metrics.csv`.
Limitations, all in one list: end of `results/factsheet.md`. Analysis plan and every post-hoc change:
`plan/analysis-plan.md`. The reports of the first three rounds (three systems) are written to
`results/report-*.md` (round 2: `*-v2.md`, round 3: `*-v3.md`).

## Layout

```
plan/analysis-plan.md     questions, metrics, tests; deviations logged with dates
plan/item-writing-rules.md frozen rules for the paper-set items
results/                  reports and the tables behind them, written by the scripts (not tracked)
supplementary/            supplementary tables, written by the scripts (not tracked; S19 and S20 are hand-written and ship with the paper)
models/MODELS.md          pinned weights (PINS_*.json) and the serving stack of each environment
DATA.md                   source, revision, licence and checksum of every benchmark file
DEPOSIT.md                README of the data deposit (raw outputs, article sets, human marks), with the commands to rebuild every table from it
requirements.lock.txt     analysis environment
```

### Scripts

`<data>` is the data root (`SYSTEM_ONE_EVAL_DATA`, default this folder); raw model outputs go to
`<data>/results/raw/<system>/`, and the human marks are read from `<data>/results/annotations/`.

Data and questions

| script | what it does | writes |
|---|---|---|
| `paths.py` | resolves the data root and the machine-specific locations | nothing (imported) |
| `questions.py` | frozen question wording, version 1 (hashed into every result row) | nothing (imported) |
| `questions2.py` | frozen question wording, version 2 (nine round-2 sets) | nothing (imported) |
| `questions3.py` | question lookup for the paper sets, which reuse the frozen PubMedQA question | nothing (imported) |
| `datasets.py` | benchmark loaders, items as (id, state, gold); PubMedQA `long_answer` is never sent | nothing (imported) |
| `fetch_data.py` | fetches the nine round-2 sets at pinned sources | `<data>/data/*.jsonl`, `MANIFEST.json` |
| `fetch_epmc.py` | post-release paper set from Europe PMC (September window), seeded draw | `<data>/data/epmc-2026-09/` candidates, selection, manifest |
| `topup_epmc.py` | seeded top-up order for the `sn_fields` answer-key check | `<data>/data/epmc-2026-09/topup-order.jsonl`, `MANIFEST-topup.json` |
| `fetch_epmc_b.py` | second paper set (`epmc2026b`, October window), same code as `fetch_epmc.py` | `<data>/data/epmc-2026-10-r2/` candidates, selection, manifest |
| `preprint_title_check.py` | searches each selected paper's title among Europe PMC preprints | `preprint_title_hits.json`, `preprint_title_near.json` in the set's folder |
| `strictness_jobs.py` | rebuilds the job list of the 32,919 eligibility criteria (reads the `kb-management` repository) | nothing (imported) |

Runners

| script | what it does | writes |
|---|---|---|
| `run_local.py` | laya-mlx runner (Apple Silicon) | raw rows, `laya` |
| `run_hosted.py` | hosted Jev runner, pinned model id, two repeat passes | raw rows, `jev` |
| `run_strictness_hosted.py` | hosted Jev over the 32,919 eligibility criteria | `<data>/results/raw/jev/strictness.jsonl` |
| `run_nimble.py` | Nimble-9B runner (GPU server) | raw rows, `nimble` |
| `run_clef.py` | Clef and Clef-flash runner (GPU server) | raw rows and run file, `clef`, `clef_flash` |
| `run_decider.py` | Decider v1.1 27B runner (GPU server) | raw rows and run file, `decider` |
| `run_innerjev.py` | InnerJev-27B runner (GPU server) | raw rows and run file, `innerjev` |
| `run_gliner.py` | GLiNER2.5-Decide runner (GPU server) | raw rows and run file, `gliner_decide` |
| `run_meddecider.py` | MedDecider runner, post hoc medical models (GPU server) | raw rows and run file, `meddecider_*` |
| `run_biodecision.py` | BioDecision-4B v2 runner, post hoc medical model (GPU server) | raw rows and run file, `biodecision_4b` |
| `models/dl_models.py` | downloads Clef, Clef-flash, Decider and InnerJev at pinned revisions | weights cache and `PINS.json` on the GPU server |
| `models/dl_medical.py` | downloads the medical models and their Qwen bases at pinned revisions | weights cache and `PINS_medical.json` on the GPU server |
| `models/dl_gemma.py` | downloads Gemma-4-31B-it, base of MedDecider-31B | weights cache, appends to `PINS_medical.json` |
| `models/build_envs.sh` | builds the Clef and Decider environments | `venvs/clef`, `venvs/decider` on the GPU server |
| `models/build_envs2.sh` | builds the InnerJev and GLiNER environments, pins GLiNER2.5-Decide | `venvs/innerjev`, `venvs/gliner`, `PINS.json` |
| `models/build_envs_medical.sh` | builds the MedDecider environment and a first BioDecision environment | `venvs/meddecider`, `venvs/biodecision` |
| `models/build_env_bio3.sh` | rebuilds the BioDecision environment as used for the runs (vllm 0.32.0+cu129) | `venvs/biodecision` |

Scoring and analysis

| script | what it does | writes |
|---|---|---|
| `score.py` | scores one system against the plan (`SYSTEM=laya\|jev\|nimble`, `SETS=v1\|v2\|v3`) | `results/report-<system>[-v2\|-v3].md` |
| `compare.py` | hosted against local on identical items, hosted repeatability | `results/report-compare[-v2\|-v3].md` |
| `compare3.py` | three systems on identical items, Nimble against Jev paired | `results/report-compare3[-v2\|-v3].md` |
| `resample.py` | bootstrap helpers: vectorised AUROC and the cluster map | nothing (imported) |
| `compare8.py` | eight systems on the 13 core sets: AUROC, accuracy, calibration, difference to Jev, repeatability | `results/report-eight.md`, `eight.csv`, `repeatability.csv` |
| `added_analyses.py` | pooled difference to Jev, held-out thresholds, threshold transfer, error overlap | `results/report-added.md`, `pooled.csv`, `heldout.csv`, `transfer.csv`, `overlap.csv` |
| `efficiency.py` | seconds per item, throughput, memory, wall time, cost | `results/report-efficiency.md`, `efficiency.csv`, `per-set-efficiency.csv` |
| `date_subsets.py` | AUROC on papers and FDA recalls by date, eight systems | `results/date-subsets.csv`, `report-date-subsets.md` |
| `paper_set_b.py` | scores the second paper set (`epmc2026b`) | `results/epmc2026b.csv`, `report-epmc2026b.md` |
| `confidence_bands.py` | accuracy among the most confident items | `results/confidence-bands.csv` |
| `human_checked_subset.py` | AUROC on the papers with a human-reviewed key | `results/human-checked-subset.csv`, `report-human-checked-subset.md` |
| `compare_medical.py` | medical models on the biomedical sets, post hoc | `results/report-medical.md` |
| `base_family_overlap.py` | agreement with Jev by base model family (Qwen against Gemma), post hoc | `results/report-base-family.md`, `supplementary/table-S18-base-family.csv` |
| `trend.py` | eligibility trend by topic, for either label source | prints the table |
| `compare_sheet.py` | agreement on the 74-item blinded sheet | prints aggregates only |

Reports, tables and figures

| script | what it does | writes |
|---|---|---|
| `make_supplementary.py` | builds the supplementary tables from the frozen sources and `results/*.csv` | `supplementary/table-S1` to `S17` |
| `factsheet.py` | numbered facts for the manuscript, every number read from the tables | `results/factsheet.md` |
| `make_deposit.py` | builds the public data deposit: raw outputs, article sets, human marks, openFDA file (no third-party benchmark text) | the folder given, its `MANIFEST.tsv` and a zip; `DEPOSIT.md` becomes its README |
| `figures/figures.qmd` | Figures 1 to 7 from `results/*.csv` (R, ggplot2; `quarto render figures/figures.qmd`). The paper numbers them by first citation: its Figures 4, 5, 6 and 7 are Figures 5, 7, 4 and 6 here | `figures/out/*.pdf` (gitignored) |
| `dashboard.py` | review page over the raw outputs, from `dashboard_template.html` | `<data>/dashboard/index.html` |

Checks

| script | what it does | writes |
|---|---|---|
| `check_key.py` | confirms the API key works without printing it | prints the status |
| `probe_contamination.py` | searches item spans in a system's published training data | `<data>/results/probes-<sets>.json` |
| `probe_contamination_grep.py` | the same probe in one pass, for large training-data dumps | `<data>/results/probes-grep-<sets>.json` |
| `make_check_sheet_b.py` | blinded answer-key check sheet for `epmc2026b` | the sheet (path given) and `check-sheet-key.json` in the set's folder |
| `make_check_page_b.py` | the same check as a one-item-per-screen marking page, no key in the page | the page (path given) |

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
cp .env.example .env            # TYPESAFE_API_KEY (hosted runs); SYSTEM_ONE_EVAL_DATA (optional)
.venv/bin/python run_local.py && .venv/bin/python run_hosted.py
SYSTEM=jev .venv/bin/python score.py && .venv/bin/python compare3.py
# round 2: .venv/bin/python fetch_data.py, then pass `v2` to the runners and SETS=v2 to scoring
# eight systems (after the GPU runners of the script index; weights and environments: models/MODELS.md):
for s in compare8 added_analyses efficiency date_subsets paper_set_b confidence_bands human_checked_subset; do
  .venv/bin/python $s.py; done
.venv/bin/python make_supplementary.py && .venv/bin/python factsheet.py
```

The hosted arm cost about US$0.57 on 2026-09-29 and US$0.94 for round 2.

## Licence

The code is released under the MIT licence (`LICENSE`). The data deposit has its own licence (`DEPOSIT.md`).
