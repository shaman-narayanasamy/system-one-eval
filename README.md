# system-one-eval

Code for the preprint "Benchmarking hosted and local System One models on regulated and sensitive
text" (Narayanasamy, 2026).

Eight System One models (SOMs) answer the same yes/no questions on 13 datasets of regulated and
sensitive text: US tax statutes, NDA clauses, biomedical abstracts, prompt injections, FDA recalls,
central-bank communication, privacy policies, insurance coverage and drug-effect sentences. Three
sets of recent research articles serve as memorisation controls. One SOM is the hosted Jev API
(`jev-1.13.0`). The other seven are open models run locally, six on one A100 GPU and one on an
Apple Silicon laptop. The question wording was frozen
before the first call, and every item was sent twice.

## Code, data and tables

- **Code**, frozen questions and the analysis plan with every dated deviation: this repository.
- **Data**: the raw outputs of every SOM, the in-house article datasets and the human review of
  their answer keys are on Zenodo, https://doi.org/10.5281/zenodo.25160263. `DEPOSIT.md` lists the
  contents.
- **Supplementary tables**: published with the paper.

The repository holds no data. The scripts write every report to `results/` and every table to
`supplementary/`, and git ignores both.

## Install

The analysis needs Python 3.12. The figures need R and Quarto, with the R packages dplyr, tidyr,
readr, forcats, ggplot2, ggrepel and patchwork.

```bash
git clone https://github.com/shaman-narayanasamy/system-one-eval.git && cd system-one-eval
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
cp .env.example .env    # set SYSTEM_ONE_EVAL_DATA to the unpacked data deposit
```

## Rebuild the results

Unpack the Zenodo deposit, point `SYSTEM_ONE_EVAL_DATA` in `.env` at it and fetch the third-party
benchmark files, as described in `DEPOSIT.md` and `DATA.md`. Then:

```bash
for v in v1 v2 v3; do
  for s in laya jev nimble; do SETS=$v SYSTEM=$s .venv/bin/python score.py; done
  SETS=$v .venv/bin/python compare.py; SETS=$v .venv/bin/python compare3.py
done
for s in compare8 added_analyses efficiency date_subsets paper_set_b confidence_bands \
         human_checked_subset compare_medical base_family_overlap; do .venv/bin/python $s.py; done
.venv/bin/python make_supplementary.py && .venv/bin/python factsheet.py
quarto render figures/figures.qmd
```

No step calls a model. The Python steps take about 12 minutes on a laptop.

## Run the models again

The hosted runner needs a TypeSafe API key in `.env` (copy `.env.example`; `check_key.py` tests the
key without printing it). The local runners need the pinned weights and serving environments
described in `models/MODELS.md`. Each runner writes one raw output file per dataset.

## Layout

```
plan/             analysis plan with dated deviations; rules for writing the article items
models/           pinned weights, environment builds and download scripts for the GPU server
figures/          figures.qmd draws the seven figures of the paper (R, ggplot2)
questions*.py     frozen question wording
datasets.py       benchmark loaders; fetch_*.py download the benchmarks and article sets
run_*.py          the runners, one per model
score.py, compare*.py and the other analysis scripts
make_supplementary.py, factsheet.py, make_deposit.py
```

`paths.py` resolves the data folder (`SYSTEM_ONE_EVAL_DATA`) and the machine-specific locations.
`strictness_jobs.py`, `run_strictness_hosted.py`, `trend.py` and `compare_sheet.py` belong to a
separate study of eligibility criteria and are not used in this one.

## Licence and citation

The code is released under the MIT licence. The data deposit is CC BY 4.0.

If you use this code or data, please cite:

Narayanasamy S. (2026). Benchmarking hosted and local System One models on regulated and sensitive
text. arXiv:2612.22646. https://doi.org/10.48550/arXiv.2612.22646

Narayanasamy S. (2026). Data for "Benchmarking hosted and local System One models on regulated and
sensitive text". Zenodo. https://doi.org/10.5281/zenodo.25160263
