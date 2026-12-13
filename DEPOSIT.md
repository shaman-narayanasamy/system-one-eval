# Data for "Benchmarking hosted and local System One models on regulated and sensitive text"

This deposit holds what the code repository cannot rebuild without a GPU, an API key or a live
source: the raw output of every model run, the post-release article datasets and the FDA recall file
as fetched. The code is in the repository `system-one-eval`. `make_deposit.py` there built this
folder, and `MANIFEST.tsv` lists every file with its size and sha256.

Unpacked, the folder is a data root for the code. Set `SYSTEM_ONE_EVAL_DATA` to its path.

## Contents

**`results/raw/<som>/`** has one file per dataset and one row per item and pass. A row holds
the item id, the gold label, the probability of yes returned by the SOM (`noul`), the seconds
taken and the pinned model version or weights revision. No row holds item text. `RUN*.json`
record wall time and peak GPU memory of a pass. The folders are the eight SOMs of the study
(`jev`, `decider`, `innerjev`, `clef`, `clef_flash`, `nimble`, `laya`, `gliner_decide`), the
second passes of laya-mlx and Nimble (`laya-pass2`, `nimble-pass2`) and the medical models run
post hoc (`meddecider_4b`, `meddecider_9b`, `meddecider_27b`, `meddecider_31b`, `biodecision_4b`).

**`results/annotations/`** holds the human review of the answer keys of `epmc2026_sn` (PubMed
human-reviewed). `epmc-check-marks.jsonl` (45 items) and `epmc-check-marks-topup.jsonl` (the 8 items
added on 2026-10-12) give the author's mark and its date per item. `epmc-check-marks-second.jsonl`
records the two items that were shown a second time after a skip (three rows), and
`epmc-check-rulings.jsonl` the seven items where mark and key differed, each with its ruling. Every
row names its article by PMCID.

**`data/epmc-2026-09/`** and **`data/epmc-2026-10-r2/`** are the post-release article datasets
(`epmc2026`, `epmc2026_sn` and `epmc2026b` in the paper). Each folder has the Europe PMC query,
fetch time and seed (`MANIFEST.json`), every candidate record (`candidates.jsonl`), the seeded
selection (`selected.jsonl`) and the items (`items.jsonl`: question, answer key, evidence
sentence, and the abstract with its conclusion removed). `items-topup.jsonl` holds the eight
items added to `epmc2026_sn` on 2026-10-12. The item files are the ones frozen by checksum in
`plan/analysis-plan.md` before any model saw them. Every article is CC BY, and every row carries
the PMCID, title and journal of its article.

**`data/openfda-enforcement-2026.jsonl`** is the FDA recall set as fetched on 2026-09-30. openFDA
is a live API, so a later fetch can differ and this file is the dataset. US government data,
public domain.

**`data/MANIFEST.json`** and **`data/MANIFEST.v1.json`** record source, split, revision and label
counts of every benchmark file as written at download.

## Not included

The other benchmark files are third-party data under their own licences, some of them
non-commercial, and are not redistributed here. `DATA.md` in the repository gives source,
revision and sha256 of each file. `fetch_data.py` fetches the nine round-2 sets. The outputs of
the contamination probes are left out because they quote benchmark text. The full texts of the
articles are left out, and so are the working files of the item writing.

## Use

```bash
unzip system-one-eval-data.zip -d system-one-eval-data
cd system-one-eval          # the code repository
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
echo "SYSTEM_ONE_EVAL_DATA=/path/to/system-one-eval-data" > .env
.venv/bin/python fetch_data.py        # round-2 benchmark files (about 7 MB); it also refetches openFDA
unzip -o ../system-one-eval-data.zip data/openfda-enforcement-2026.jsonl data/MANIFEST.json \
  -d /path/to/system-one-eval-data     # put the deposited openFDA file and its record back
# the four round-1 benchmark files: see DATA.md
```

`fetch_data.py` takes the head of each source repository and prints the revision of each file it
fetched. These should be the revisions listed in `DATA.md`. On 2026-12-10 they were, and the seven
fetched files were identical to the originals. openFDA had 1,406 records for the same window on
that day against 1,360 in the study.

Then the reports and tables are rebuilt from the raw outputs:

```bash
for v in v1 v2 v3; do
  for s in laya jev nimble; do SETS=$v SYSTEM=$s .venv/bin/python score.py; done
  SETS=$v .venv/bin/python compare.py; SETS=$v .venv/bin/python compare3.py
done
for s in compare8 added_analyses efficiency date_subsets paper_set_b confidence_bands \
         human_checked_subset compare_medical base_family_overlap; do .venv/bin/python $s.py; done
.venv/bin/python make_supplementary.py && .venv/bin/python factsheet.py
```

No step above calls a model, and the whole rebuild takes about 12 minutes on a laptop. It writes
the reports to `results/` and the supplementary tables to `supplementary/`; the tables should give
the numbers published with the paper. In our check from this deposit two fitted columns differed
from the 14th significant digit on (calibration `slope` in `eight.csv` and its supplementary table,
`ece_scaled` in `heldout.csv` and its supplementary table), and the header of the fact sheet
carries the commit it was built from. To run the models again, see the runners in the
repository's README and `models/MODELS.md`.

## Licence and citation

This deposit is released under CC BY 4.0. The Europe PMC abstracts in the article datasets are
CC BY from their publishers, and every row names its article by PMCID, title and journal. The
openFDA file is US government data in the public domain.

The raw outputs repeat the item ids and gold labels of the benchmark datasets. For five of them these
stay under the non-commercial licence of their source: the two central bank datasets (WCB, CC
BY-NC-SA 4.0), privacy policy entailment (APP-350, CC BY-NC 3.0) and the two OPP-115 datasets (CC
BY-NC).

Cite the deposit as:

Narayanasamy S. (2026). Data for "Benchmarking hosted and local System One models on regulated and
sensitive text". Zenodo. https://doi.org/10.5281/zenodo.25160263

and the study as:

Narayanasamy S. (2026). Benchmarking hosted and local System One models on regulated and sensitive
text. Preprint.
