# Data provenance

Where every benchmark file under `<data>/data/` comes from. `<data>` is the data root
(`SYSTEM_ONE_EVAL_DATA`, see `paths.py`). No benchmark file is redistributed in this repository.
Label origin, licence and citation of each set: `supplementary/table-S1-datasets.csv`, written by
`make_supplementary.py`.

## Round 1: four sets without a fetch script

The four files were written on 2026-09-28, one day before the analysis plan, and the script that
wrote them was not kept. Recorded at the time (`<data>/data/MANIFEST.v1.json`): repository, config,
split, columns, item count and label counts. The revision was not recorded. The revision below is
the head of each repository on 2026-09-28, read from its public commit history on 2026-12-09; no
later commit exists in any of the three repositories.

| set | Hugging Face dataset | config | split | revision (head on 2026-09-28) | items | licence (Table S1) |
|---|---|---|---|---|---|---|
| `sara` | `nguha/legalbench` | `sara_entailment` | test | `daec8237410aa23e3faf4bc41ad8b3a7e1696826` (2026-03-30) | 272 | MIT (LegalBench task) |
| `contract_nli` | `nguha/legalbench` | `contract_nli_confidentiality_of_agreement` | test | same | 82 | CC BY 4.0 |
| `pubmedqa` | `qiaojin/PubMedQA` | `pqa_labeled` | train | `9001f2853fb87cab8d220904e0de81ac6973b318` (2024-03-06) | 1,000 | MIT (dataset card) |
| `injection` | `deepset/prompt-injections` | default | test | `4f61ecb038e9c3fb77e21034b22511b523772cdd` (2024-07-30) | 116 | Apache 2.0 |

The LegalBench revision is the one `fetch_data.py` recorded for the round-2 LegalBench tasks two
days later.

Sampling: none. Each file is the full split, one JSON object per row with the columns of the source
(plan, "Datasets (full sets, no subsampling)"). Item ids come from `datasets.py`: `index` for the
two LegalBench tasks, `pubid` for PubMedQA, and the row number for the prompt-injection set, so the
row order of that file matters.

Files as used in the study:

| file under `<data>/data/` | rows | labels | sha256 |
|---|---|---|---|
| `legalbench-sara_entailment.test.jsonl` | 272 | Entailment 136, Contradiction 136 | `63f4ec608a24dc350c3073fcc9b86fc5bd647150a5cb26f3a2a269dd2f0fc093` |
| `legalbench-contract_nli_confidentiality_of_agreement.test.jsonl` | 82 | Yes 41, No 41 | `c13b842f01e1c5a448feb1294ec53af5b7ae8a23a86c274285c3dccee1b6c6d7` |
| `PubMedQA-pqa_labeled.train.jsonl` | 1,000 | yes 552, no 338, maybe 110 | `954d714537f3c35c83958e5e3d590e27e4b0a7b042eae61fd464df26bc08cbaa` |
| `prompt-injections.test.jsonl` | 116 | 1: 60, 0: 56 | `27f2852fd9dad521710062278fb9724839bded897d3b1b3fe4526d6997fa337c` |

## Round 2: nine sets, `fetch_data.py`

`fetch_data.py` takes the head revision at fetch time and records it in `<data>/data/MANIFEST.json`.
Recorded on 2026-09-30:

| sets | source | revision |
|---|---|---|
| `privacy_qa`, `privacy_entailment`, `opp_third_party`, `opp_retention`, `insurance` | `nguha/legalbench`, test | `daec8237410aa23e3faf4bc41ad8b3a7e1696826` |
| `wcb_stance`, `wcb_forward` | `gtfintechlab/all_annotated_sentences_25000`, config `5768`, test | `4f0f2a418e336cac4cb3177a86765ad511ca38d5` |
| `phee` | `github.com/ZhaoyueSun/PHEE`, `data/json/test.json` | `41489b08675d0b63a1eb7cd4f2d1946952833eb1` |
| `openfda` | `api.fda.gov/{drug,device,food}/enforcement`, report dates 2026-01-01 to 2026-09-30 | fetched 2026-09-30T10:44:09+00:00; 3,819 records, 1,360 after one product per recall event and class |

openFDA is a live API, so the fetched file is the data set and a later fetch can differ.

## Post-release article sets

`fetch_epmc.py`, `topup_epmc.py` and `fetch_epmc_b.py` select the articles from Europe PMC with a
seeded draw. The items (question and answer key per article) were written afterwards under
`plan/item-writing-rules.md` and frozen with a checksum in the plan (entries of 2026-09-30,
2026-10-12 and 2026-10-13). They are in `<data>/data/epmc-2026-09/` and
`<data>/data/epmc-2026-10-r2/`.
