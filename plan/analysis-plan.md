# Analysis plan (written before any hosted call)

Drafted 2026-09-29, before the first request to the TypeSafe API. Any change after the first run
is recorded in the "Deviations" section at the end, with its date and reason.

## Question

How do System One classifiers behave on regulated-domain text (tax, legal, biomedical, clinical
eligibility, prompt injection), and does a locally run open reimplementation match the hosted
model closely enough to be used where data cannot leave the premises?

Prior independent evaluations (as of 2026-09-29) cover general benchmarks, spam and phishing.
None found covers clinical, legal or tax text, the effect of input length, or hosted against
local on identical items.

## Systems

| id | system | version recorded |
|---|---|---|
| `jev` | TypeSafe hosted, `POST https://api.typesafe.ai/v1/systemone` | pinned `jev-1.13.0`; response `model` field logged per call |
| `laya` | `laya-mlx`, local, Apple Silicon | package version and weights revision from `requirements.lock.txt` |

Model pinned to the versioned id, not the `jev-latest` alias, because the alias can move.

## Datasets (full sets, no subsampling)

| set | n | primitive | label |
|---|---|---|---|
| LegalBench `sara_entailment` (US tax statutes) | 272 | Noul | Entailment / Contradiction |
| LegalBench `contract_nli_confidentiality_of_agreement` | 82 | Noul | Yes / No |
| PubMedQA `pqa_labeled` | 1,000 | Noul | yes / no / maybe |
| deepset `prompt-injections` test | 116 | Noul | 1 / 0 |
| ClinicalTrials.gov eligibility exclusions (public registry text) | 32,919 | Choice (3) | human marks on the 74-item blinded sheet only |

PubMedQA: `state` carries `question` and `context` only. `long_answer` is **excluded**; it states
the answer.

## Fixed question wording

Written once, identical for both systems, stored in `questions.py` and hashed into every result
row. Rephrasings for the wording test are fixed in the same file before the run.

## Metrics and tests

| question | measure | test / interval |
|---|---|---|
| accuracy | accuracy per set | Wilson 95% |
| hosted vs local, same items | paired disagreement | McNemar exact; bootstrap CI on the difference |
| probability quality (Noul) | Brier, log loss, ECE (15 equal-width bins) | bootstrap CI; ECE noise floor from 200 label resamples |
| over/under-confidence | calibration slope and intercept (logistic) | bootstrap CI |
| does the number rank right above wrong | AUROC of the probability for correctness; risk-coverage curve | DeLong or bootstrap |
| PubMedQA `maybe` | distribution of Noul on `maybe` items vs yes/no items | Mann-Whitney U |
| wording sensitivity | flip rate across fixed rephrasings | Cochran's Q |
| input length | correctness vs log(state length) | logistic regression, slope CI |
| repeatability | flip rate across 2 identical requests | proportion with Wilson CI |
| clinical agreement | hosted vs local label agreement on 32,919 | Cohen's kappa, bootstrap CI |

Multiple comparisons: Holm across sets within each question.

## Semantics that change interpretation (from TypeSafe docs, read 2026-09-29)

- Choice/Score `confidence` = (k·p_max − 1)/(k − 1) for k options: a **concentration**
  measure, not P(correct). Calibration is assessed on the probabilities, never on `confidence`.
- Noul has no `confidence` field; the Noul value is the probability of yes.
- Probabilities are returned quantised to 0.01; exact 0 and 1 occur. Log loss floors at 0.005.
- Vendor-declared weaknesses for jev-1.13 include numbers, indirection, and large irrelevant
  state. SARA exercises numbers and indirection; results there are reported against that warning.

## What would count as a finding

- Hosted and local disagree beyond chance on regulated text (McNemar p < 0.05 after Holm).
- A length effect whose slope CI excludes zero.
- Noul values on PubMedQA `maybe` not centred near 0.5.
Null results are reported with the same prominence.

## Deviations

**2026-09-29, before any run: hosted arm deferred.** The API key could not be installed safely from
a phone, and SN chose to proceed with the local model alone. Every hosted-vs-local comparison in
the metrics table is postponed, not dropped. The study question for this round becomes: how does
an open, locally run System One model behave on regulated-domain text?

**2026-09-29, before any run: ContractNLI wording corrected.** The first draft of the question
described a different ContractNLI hypothesis (explicit identification). Replaced with the task's
own hypothesis from the LegalBench README: the Receiving Party shall not disclose the fact that
the Agreement was agreed or negotiated. SARA wording aligned to the task's term "entailed".
No item had been run under either draft.

**Local model facts recorded before the run** (from the package source and shipped config):

- Total input window **512 tokens**, of which up to 192 are the question prefix, so roughly
  **320 tokens of state**. The hosted model's is 32k. Truncation keeps the start and cuts the end.
  Pre-run estimate (assumed the full 192-token prefix): PubMedQA 386/1,000 (39%) over; SARA 0%;
  ContractNLI 2%; injections 0%. **Corrected after the run**: actual prefixes are shorter, so
  measured truncation is PubMedQA 4% of yes/no items, ContractNLI 1%, SARA and injections 0%. Every row logs state tokens and tokens seen, and the length analysis uses them.
- Shipped Noul temperature 1.98 (within the package's [0.5, 5] clamp). The only clamped bucket is
  `choice:11+` (0.1006), which no set in this round uses.
- Local `confidence` is normalised entropy, 1 − H(p)/log(k), a different formula from the hosted
  model's. The 2026-09-21 result (165 of 32,919 above 0.7) was thresholded on this entropy
  measure; for three options it requires a top probability near 0.92.

**2026-09-29, after the first local run: two columns added post hoc.** A majority-label baseline
and the AUROC of the probability against the gold label (discrimination). Both were added because
PubMedQA accuracy (61.2%) matched the share of yes labels (62.0%) and the model answered yes to
94.7% of items; accuracy alone could not distinguish learning from bias. These are declared as
post-hoc and reported as such.

**2026-09-29, after the local run: hosted arm restored.** The API key was installed from the
laptop. The hosted arm runs the same items with the same frozen questions (version
`448158fe14f0`), pinned to `jev-1.13.0`. Two identical passes (epochs 0 and 1) measure
repeatability as planned. The hosted-vs-local comparisons in the metrics table are back in scope.

**2026-09-29, after both runs: exploratory threshold table added post hoc.** Hosted Noul values
sat below 0.5 on true items for ContractNLI and injections (AUROC 0.99-1.00, accuracy 82-85%).
The table shows accuracy at the best in-sample threshold. It is optimistic by construction, is
labelled exploratory, and is not reported as a result.

**Main threat to validity, recorded now:** all four sets are public and predate the hosted model,
so part of its performance may be memorisation. The only labels in this project that cannot have
been trained on are the 74 human-marked eligibility items.

**2026-09-29: hosted strictness run and sheet comparison.** Hosted Jev re-labelled all 32,919
criteria with the identical question and full criterion text (the original sent 400 characters).
The trend table and label mix are descriptive; no trend test was pre-specified. The sheet
comparison adds a model annotator (Claude), written and committed before any model label was
viewed, excluding items 1-6 whose human marks were visible. It is reported as a second rater,
never as ground truth.

**2026-09-29, after the hosted and small-local results: third system added post hoc.**
Bespoke-Nimble-9B (Apache 2.0 weights, Qwen3.5-9B LoRA), revision `bd792f44ec8e`, Nimble code
commit `62076b4`, run locally on one A100 (GPU server) with default temperature 1.0. Added to
answer whether a larger open model closes the gap for on-premises use. Format translation only:
Nimble's boolean field takes one description, so the frozen Noul instructions and both criteria
were joined verbatim. Contamination check before scoring: 1,415 eight-word item spans searched
in Nimble's published training and evaluation data, zero hits.

**2026-09-30: `report-compare3.md` regenerated; no method change.** The committed report did not
match its committed code: re-running `compare3.py` at commit `073e62f` moved two bootstrap CI
endpoints by 0.01 (hosted Jev SARA AUROC lower bound 0.92 to 0.93; small local ContractNLI upper
bound 0.75 to 0.74). Point estimates, tests and conclusions are unchanged. The report now matches
the code. Found while moving inputs and raw outputs out of the repository (`paths.py`,
`SYSTEM_ONE_EVAL_DATA`); the move itself changes no computation.

**2026-09-30, after all version-1 results: expansion to nine further sets (question version 2).**
SN chose to extend the study to domains the first round did not cover: pharmaceutical regulation,
central-bank communication, privacy policies, insurance coverage and pharmacovigilance. The whole
expansion is post hoc and is reported separately from the version-1 results, which do not change.
Written and committed before any model call on these items.

*Sets* (`fetch_data.py`; sources pinned, listed in `data/MANIFEST.json`; full test splits, no
subsampling). Gold `None` items are excluded from accuracy and AUROC and scored separately, as
PubMedQA `maybe` is.

| set | source | n | gold yes / no / None |
|---|---|---|---|
| `openfda` | openFDA enforcement reports, drug + device + food, report date 2026-01-01 to 2026-09-30 (fetched 2026-09-30), one product per recall event and class | 1,360 | Class I 250 / Class II-III 1,110 / 0 |
| `wcb_stance` | World Central Banks, seed 5768 test | 3,750 | hawkish 1,074 / dovish 1,252 / neutral + irrelevant 1,424 |
| `wcb_forward` | same sentences | 3,750 | forward looking 1,665 / 2,085 / 0 |
| `privacy_qa` | LegalBench `privacy_policy_qa` | 10,923 | 5,449 / 5,474 / 0 |
| `privacy_entailment` | LegalBench `privacy_policy_entailment` | 4,335 | 3,741 / 594 / 0 |
| `opp_third_party` | LegalBench `opp115_third_party_sharing_collection` | 2,364 | 1,182 / 1,182 / 0 |
| `opp_retention` | LegalBench `opp115_data_retention` | 304 | 152 / 152 / 0 |
| `insurance` | LegalBench `insurance_policy_interpretation` | 133 | covered 47 / not covered 27 / ambiguous 59 |
| `phee` | PHEE test | 968 | adverse 851 / therapeutic 93 / both 24 |

*Questions*: `questions2.py`, version `2629c794f2a5`, frozen now; version 1 (`448158fe14f0`) is
unchanged. Criteria paraphrase each dataset's own label definitions (21 CFR 7.3(m) for recalls).
All nine are Noul questions, so every version-1 metric applies without new code paths.

*Systems*: unchanged pins. Hosted `jev-1.13.0`, two identical passes; laya-mlx 0.2.0 with the
same weights; Nimble-9B revision `bd792f44ec8e` with code `62076b4` (newer Nimble releases of
2026-09-23 and 2026-09-30 are not used).

*Measures*: as in the metrics table: accuracy with Wilson CI against the majority baseline, AUROC
with bootstrap CI, Brier, ECE with noise floor, calibration slope, Nimble vs Jev McNemar with Holm
across the nine sets, repeatability across the two hosted passes. Noul on gold-`None` items vs
yes/no items: Mann-Whitney U, Holm across the three sets that have them (does the model hedge on
ambiguous insurance claims, neutral central-bank sentences, and sentences with both effects).

*Contamination*: before any model call, one eight-word span per item was searched in Nimble's
published training and evaluation data (`probe_contamination.py`; 27,773 of 27,887 items long
enough to probe): zero hits. A positive control span taken from that training file was found.
Risk by release date: LegalBench privacy and insurance sets public since 2023 and PHEE since
2022 (high); WCB released 2025, before Jev's release (2026-09-10) and Nimble's base model
Qwen3.5 (2026-02-27) (moderate); openFDA 2026 records postdate Qwen3.5, and those reported after
2026-09-10 postdate every system run here (low).

*Pre-specified secondary analysis*: `openfda` restricted to report dates after 2026-09-10 (n = 70,
22 Class I), the only items that cannot be in any system's training data. Descriptive at this size.

*Cost*: estimated US$0.45-0.80 for both hosted passes (about 55,800 calls).

**2026-09-30, after round 2: post-release paper set (`epmc2026`), planned before any item exists.**
Round 1's PubMedQA (2019) may be memorised. This set repeats the same task on papers first published
after every system's release, so memorisation is excluded by date.

*Papers* (`fetch_epmc.py`, Europe PMC, fetched 2026-09-30): first published 2026-09-11 to 09-30;
peer-reviewed research article; open access with full text; CC BY or CC0; not a preprint and no
linked preprint (`HAS_PREPRINT`); a structured abstract with a labelled conclusion, so the answer
can be removed mechanically. 7,280 eligible, 2,581 with a labelled conclusion. A title search of the
selected papers against every preprint Europe PMC indexes found 2 more with earlier preprints
(Research Square, Preprints.org); both are excluded and replaced from the same seeded draw.
Draw (seed 20260930): `main`, 400 at random; `sn_fields`, 50 from microbiome, metagenomics,
microbiology, antimicrobial resistance, infection genomics and bioinformatics, for SN's check.

*Task*: identical to round-1 PubMedQA. State = {question, abstract without its conclusion}; the
frozen PubMedQA question (version 1 wording) is reused unchanged. One item per paper, written by
Claude under `plan/item-writing-rules.md`; the answer key is the authors' conclusion.

*Answer-key check (human)*: SN marks the 50 `sn_fields` items blind to the key (sees abstract with
conclusion and the question). Reported: agreement and Cohen's kappa between SN and the key. The
check sample is restricted to SN's fields, not random over the set, and is reported as such.

*Measures*: as for PubMedQA in round 1 (AUROC, accuracy vs majority baseline, calibration, `maybe`
analysis, Nimble vs Jev McNemar). Primary: `main`. Secondary: `sn_fields`, and the comparison with
round-1 PubMedQA AUROC per system (descriptive: different papers, same task).

*Contamination*: excluded by date and the preprint checks; the Nimble data probe is still run.
*Limitation*: items are written by an LLM, which may phrase questions in ways LLM-based systems find
easier; the human check bounds key errors, not this.

**2026-09-30, `epmc2026`, before any model call: text-cleaning fix, redraw, one analysis added.**
- *Fix.* The first cleaning removed every `<...>` span, so a bare "<" (e.g. "p < 0.05") deleted
  text up to the next ">": 146 of 450 selected abstracts lost a median 310 characters, mostly
  results. Now only real markup tags are removed and entities unescaped. Eligibility (a labelled
  conclusion) and the seeded draw were re-run on clean text: 2,582 eligible; a third unlinked
  preprint (Research Square) was found and excluded; the draw was repeated until no selected paper
  matched a preprint title. Items for the 234 papers whose text and stratum were unchanged are
  kept; the other 216 are written anew under the same frozen rules. No item had been shown to
  any system.
- *Added, pre-specified.* The answer key follows the authors' conclusion, which can overstate the
  results the systems see. Sensitivity analysis: the same measures on items whose answer is stated
  in the abstract-without-conclusion (`stated_in_state`, recorded by the item writer). A higher
  score there than on the full set indicates that part of a system's errors are author overstatement.

**2026-09-30, `epmc2026` items frozen before any model call.** `data/epmc-2026-09/items.jsonl`,
sha256 `3c0d51134dfd333b5aa612099923b2da85d0bd593449aa9213175223ab28c775`. Two selected papers are
excluded because their abstract has a combined "Results/Discussion and Conclusions" heading, so no
separate conclusion exists (PMC13610274, PMC13600217). Items: `main` 328 of 400 papers (257 yes,
66 no, 5 maybe; 72 skipped or excluded; answer stated in the systems' text for 298); `sn_fields`
45 of 50 (27 yes, 17 no, 1 maybe). SN's check sheet holds all 45 `sn_fields` items in seeded
random order, key withheld.

**2026-09-30, after `epmc2026` results: question-only control (post hoc).** Jev scored 99.4%
accuracy (AUROC 1.00) and Nimble 95.7% (0.99), above round-1 PubMedQA. To test whether the
LLM-written questions give the answer away, hosted Jev answers every item with the abstract
replaced by an empty string (same frozen question, same state keys). Chance-level separation means
the questions carry no answer; high separation means the set measures question wording, not reading.

**2026-10-07, after all results of rounds 1 to 3: four open systems added post hoc; efficiency
measures and three analyses added.** Written and committed before any of the new systems is
downloaded, loaded or scored. Reason: a related-work scan on 2026-10-07 found that open decision
models from larger vendors were released around 2026-10-01, so a comparison limited to laya-mlx and
Nimble-9B no longer represents what a reader can run locally. SN approved the addition.

*Inclusion rule, fixed now*: open weights under Apache 2.0, released on or before 2026-10-07, able
to answer a yes/no question with a probability, fits on one A100 80 GB. Latest revision of each
family at the cut-off. No system released later is added to this paper.

| id | Hugging Face repository | base | revision on 2026-10-07 | size |
|---|---|---|---|---|
| `clef_flash` | `Cloudflare/clef-flash` | Qwen3.5-9B | `17f0b0ad64ef` | 19.1 GB |
| `clef` | `Cloudflare/clef` | Qwen3.8-27B | `2f3de3dd85f3` | 55.0 GB |
| `decider` | `perplexity-ai/pplx-decider-v1.1-27b` | Qwen3.8-27B | `3b45dead91df` | 52.2 GB |
| `innerjev` | `jylin001206/InnerJev-27B-Full` | Qwen3.8-27B | `3f229c41d97e` | 54.7 GB |

If `decider` v1.1 cannot be run with its shipped code, v1 (`5117a6c7fe73`) replaces it and the
substitution is logged here. Not added: Bosun v3.1 (0.6B, 1.7B), InnerJev-4B, Luce; stated as a
limit.

*Items and wording*: every item of rounds 1 to 3 (14 sets), frozen question versions unchanged.
Format translation only, as for Nimble: the frozen instructions and both criteria are passed
verbatim into each system's yes/no question type. Shipped defaults; no temperature, prompt or
threshold tuning. Each runner is smoke-tested on items that are not in any set before the full run.

*What "post-release" means for these systems*: `epmc2026` papers (2026-09-11 to 09-30) and the 70
late openFDA recalls postdate the base models (Qwen3.5 2026-02-27; Qwen3.8 release date to be
recorded) but precede the release of the four fine-tunes (2026-09-30 to 2026-10-05). For them
these items are "after the base model", not "after release", and are reported under that label.

*Contamination (rule 6)*: before scoring, the eight-word item spans are searched in each system's
published training data. InnerJev publishes its data. Where none is published, that is reported.

*Comparisons*: each new system against hosted Jev on the same items, per set: AUROC difference
with paired bootstrap 95% CI; McNemar exact at the 0.5 threshold. Holm across the 14 sets within
each system, and also across all system-by-set comparisons; both are reported.

*Repeatability for local systems (new)*: every local system, including laya-mlx and Nimble-9B, is
run a second time on identical inputs. Flip rate with Wilson CI, as for the hosted model.

*Efficiency measures (new, descriptive)*. Recorded per row by every new runner: wall-clock seconds
(tokenisation included), input tokens under the system's own tokenizer, batch size (1, sequential).
Recorded per run: GPU model, peak GPU memory, weights size on disk, total wall time.
- Reported: median and 95th-percentile seconds per item, items per second, tokens per second, peak
  memory.
- Hosted latency was measured with 8 concurrent requests over the network. It is the latency a
  client experiences, not compute time, and is not like for like with the local figures.
- Cost per 1,000 items: hosted = input tokens x US$0.042 per million (the rate applied in
  `run_hosted.py`); local = GPU seconds x the on-demand price of an A100 80 GB from a named
  provider, recorded with its date. The local figure is an estimate, since the runs use an
  institutional GPU and are not batched or tuned for speed.
- The server is shared, so timings carry noise from other users' jobs.

*Analyses added.* Pre-specified for the four new systems; post hoc for laya-mlx, Nimble-9B and Jev,
whose results are known.
1. *Pooled difference to Jev.* Per open system, random-effects meta-analysis across the 14 sets of
   the AUROC difference to Jev (bootstrap standard errors, Hartung-Knapp interval), with the
   prediction interval and I-squared. Equivalence margin fixed now at 0.05 AUROC: a system is
   "within margin" on a set when the 95% CI of the difference lies inside -0.05 to +0.05. The
   margin comes from the descriptive wording used for Nimble in round 2, so it is post hoc for
   Nimble.
2. *Held-out thresholds and recalibration.* For every system and every set with at least 200 scored
   items: 5-fold stratified cross-validation, repeated 20 times (seed 20261007). On the training
   folds fit (a) the accuracy-maximising threshold and (b) Platt scaling. On the held-out fold
   report accuracy at 0.5, accuracy at the fitted threshold, and ECE before and after scaling.
   Transfer: the threshold fitted on all of set A applied to set B, for every ordered pair, as the
   change in accuracy against B's own held-out threshold. This replaces the exploratory in-sample
   threshold table of 2026-09-29.
3. *Error overlap with Jev.* Per open system and set: the share of Jev's errors (0.5 threshold)
   that the open system also makes, against the share expected if errors were independent; Cohen's
   kappa on correct/incorrect. Descriptive.

**2026-10-07, amendment before any new system is loaded or scored: a fifth open system; one hosted
system considered and not added.**
- *Added*: `gliner_decide` = `fastino/GLiNER2.5-Decide`, 340M (DeBERTa-v3-large encoder), Apache
  2.0, released 2026-09-23, revision `5a7adf72a23b`. It meets the inclusion rule above and gives
  the small-model class a second member next to laya-mlx. Format translation: the frozen
  instructions become the `prompt`; the labels are `yes` and `no`, each carrying the frozen
  criterion as its description. The probability of yes is the score of `yes` divided by the sum of
  the `yes` and `no` scores. The model card warns that its scores need not form a probability
  distribution, so calibration results for this system are reported with that caveat; AUROC is
  unaffected by the normalisation. Its input limit is recorded per row, as for laya-mlx.
- *Not added*: Fastino GLiDE (hosted only, released 2026-09-30). The inclusion rule covers open
  weights run locally; GLiDE is cited as a vendor claim. Decided by SN on 2026-10-07.
- *Implementation note for analysis 1*: the repository has no SciPy. The Hartung-Knapp interval
  uses tabulated two-sided 95% t quantiles; no dependency is added.

**2026-10-07, before any new system is scored: contamination checks and runtime facts.**
- *InnerJev-27B* (training data published, revision `479c0f1de407`, 37 sources): the eight-word
  probe over all 14 sets found **9 of 82 ContractNLI items** in its training files (`cnli-25`, `-37`,
  `-39`, `-63`, `-66`, `-68`, `-69`, `-76`, `-81`); its sources list the ContractNLI training
  release (443 rows). Zero hits on the other 13 sets (29,337 items probed). InnerJev's ContractNLI
  result is reported with and without those 9 items.
- *Decider v1.1*: training rows are not published. Its manifest names 349 sources; one is
  `prompt-injections` (597 rows), the name of the dataset our 116-item injection set comes from.
  Overlap cannot be checked item by item, so Decider's injection result carries that caveat. No
  other set of ours is named in the manifest.
- *Clef, Clef-flash*: no training data published; nothing can be checked. Cloudflare's own table
  reports ContractNLI, so the dataset was at least used for evaluation.
- *GLiNER2.5-Decide*: training data not yet examined; to be done before scoring.
- *Runtimes*, each in its own virtualenv on the GPU server (driver 570.86, CUDA 12.8):
  Clef `torch 2.11.0+cu128`, `transformers 5.10.2` (as on the model card; the optional
  flash-linear-attention fast path is not installed, which can affect speed, not the code path's
  result); Decider `torch 2.14.0+cu126`, `transformers 5.17.0` (its pinned versions, CUDA 12.6
  build because the default 13.0 build does not run on this driver); InnerJev `torch 2.8.0+cu128`,
  `transformers 5.14.1`, package commit `03470fb`; GLiNER `gliner2 2.0.0`, `torch 2.8.0+cu128`,
  `transformers 5.19.0`, `peft 0.21.2`.
- *GLiNER probability*: read from the package's single-label mode, whose confidence is a softmax
  over `yes` and `no`. This equals the normalisation planned in the amendment above.
- *Smoke tests so far* (two made-up items, CPU): Clef-flash and GLiNER runners pass. The three
  27B runners are smoke-tested on the GPU before their full runs.
- *Input length*: the longest item is about 4,000 tokens under Jev's count, below every new
  system's limit (Clef 16,384; Decider 8,192; InnerJev 6,000).

**2026-10-07, before the full runs of the added systems.**
- *GLiNER2.5-Decide*: its model card names no training data, so nothing can be checked; reported
  as such.
- *GPU*: runs use GPU 2 of the server (A100 80 GB), approved by SN; GPU 0 was occupied.
- *Smoke tests*: all five runners pass on the GPU (two made-up items each, in no set).
- *Decider build headers*: its pinned `flash-linear-attention` compiles a kernel at first use and
  needs the Python 3.12 development headers, which the server lacks. The headers of CPython
  3.12.14 (python.org source, matching the server's interpreter) are supplied through
  `C_INCLUDE_PATH`. No package version changes. The first item of a Decider run includes that
  one-off compilation (108 s in the smoke test); medians are unaffected and total wall time is
  reported with that note.
- *Sets passed to every runner*: `sara contract_nli pubmedqa injection v2 v3`, two passes each.

**2026-10-07, runtime change before any added system is scored: attention library installed for
Clef and InnerJev.** The first Clef-flash run took a median 0.42 s per item at 33% GPU use. A
profile on made-up text showed the time in the pure-PyTorch fallback of the base model's
linear-attention layers, which `transformers` uses when `flash-linear-attention` is absent.
Reporting that speed would describe our environment, not the model. `flash-linear-attention 0.5.2`
(the version Decider pins) is now installed in the Clef and InnerJev environments; no other
package version changed. On the same made-up text Clef-flash went from 0.47 to 0.14 s per item.
Smoke-test answers are unchanged (Clef-flash 0.9689 / 0.0158 against 0.9689 / 0.0157; InnerJev
identical to all printed digits). `causal-conv1d`, the second optional library, is not installed,
so the convolution step still uses the fallback. The 1,006 Clef-flash rows written under the
fallback were set aside unscored and unread, and the run restarts from zero. Nimble-9B's stored
timings come from its own scorer and environment and are not re-measured.

**2026-10-07, correction after SN asked whether release dates and "post-release" items align: they
do not, as written.** Two statements above are wrong and are corrected here, not edited in place.
- *Wrong*: "Jev's release (2026-09-10)" (round-2 entry). No source supports that date. Public
  sources give limited early access on **2026-09-15**; `jev-1.13.0` is the only published version
  and no training cutoff is stated.
- *Wrong*: `epmc2026` papers were "first published after every system's release", and the late
  openFDA recalls "postdate every system run here". Dates checked on 2026-10-07 (Hugging Face
  commit times; public sources for Jev):

| system | released | base model released |
|---|---|---|
| hosted Jev (`jev-1.13.0`) | 2026-09-15 | not known |
| Laya weights; laya-mlx port | 2026-09-18; 2026-09-19 | ModernBERT-large, 2024-12-11 |
| Nimble-9B, pinned revision `bd792f44ec8e` | 2026-09-24 (repository created 2026-09-18) | Qwen3.5-9B, 2026-02-27 |
| GLiNER2.5-Decide, pinned revision | 2026-09-28 (repository created 2026-09-23) | DeBERTa-v3-large, 2021 |
| Clef, Clef-flash | 2026-10-01 | Qwen3.8-27B, 2026-08-05; Qwen3.5-9B |
| InnerJev-27B | 2026-10-02 | Qwen3.8-27B |
| Decider v1.1 | 2026-10-05 | Qwen3.8-27B |

  Items: the 400 selected papers were first published 2026-09-11 to 09-26 (not to 09-30); the 70
  late recalls were reported on 2026-09-16 (20) and 2026-09-23 (50).
- *What holds*: every paper and late recall postdates every **base** model. For hosted Jev, 190
  of the 323 scored papers (first published 2026-09-16 or later) and all 70 recalls postdate its
  public release. For the fine-tuned open systems the items are "after the base model"; Nimble's
  and InnerJev's published fine-tuning data contain none of them (probe), and the others publish
  no data.
- *Post hoc sensitivity analysis* (papers by first publication date, AUROC [95% CI]):

| subset | n | laya | GLiNER | Nimble | Jev |
|---|---|---|---|---|---|
| all | 323 | 0.63 | 0.81 | 0.99 | 1.00 |
| 2026-09-16 onward (after Jev's release) | 190 | 0.62 [0.52, 0.72] | 0.81 [0.72, 0.89] | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] |
| 2026-09-20 onward (after laya) | 89 | 0.65 [0.49, 0.80] | 0.77 [0.62, 0.90] | 1.00 [0.98, 1.00] | 1.00 [1.00, 1.00] |
| 2026-09-25 onward (after Nimble's revision) | 19 (2 no) | too few to read | | | |

  The result does not move, but the claim "excluded by date for every system" is withdrawn.
  Reports and the manuscript use the corrected wording. A set that postdates all eight systems
  needs papers first published after 2026-10-05 and is a separate decision.

**2026-10-07, robustness additions, written before Clef-flash, Clef, Decider or InnerJev is
scored.** Pre-specified for those four; post hoc for laya-mlx, GLiNER2.5-Decide, Nimble-9B and Jev.
1. *Cluster bootstrap.* Items that share a source are not independent, so item-level intervals are
   too narrow. Where a set has a grouping variable, whole groups are resampled; where it has two,
   the one with fewer distinct values is used (the conservative choice).

   | set | resampling unit | groups |
   |---|---|---|
   | `privacy_qa` | question | 390 (10,923 items) |
   | `privacy_entailment` | description | 57 (4,335 items) |
   | `wcb_stance`, `wcb_forward` | central bank | 25 (3,750 sentences) |
   | `sara` | statute | 132 (272 items) |
   | `insurance` | policy | 46 (133 items) |
   | `phee` | source report (id prefix) | counted at run time |
   | `openfda` | recall event | 1,351 (1,360 items) |
   | all other sets | item | no grouping variable in the data |

   Cluster intervals are the ones reported for these sets; item-level intervals are shown beside
   them. The pooled analysis (added analysis 1) uses the cluster-bootstrap standard errors.
2. *Intervals on the added analyses.* Held-out threshold gain: bootstrap interval on the paired
   difference in out-of-fold accuracy (fitted cut against 0.5), same resampling unit as above.
   Error overlap: bootstrap interval on the share of Jev's errors the open system also makes, and
   on kappa.
3. *Leave-one-set-out.* The pooled AUROC difference to Jev is recomputed 14 times, each time
   without one set; the range is reported. Also reported once without `wcb_forward` and once with
   the four privacy-policy sets collapsed to their mean, because those sets share sources.
4. *Scores at the ceiling.* When a system's AUROC is at or above 0.995 the percentile interval can
   collapse to a point. Those cells are flagged and reported with the number of discordant
   positive-negative pairs instead of being read as exact.
5. *Resamples.* Final reports use 10,000 bootstrap resamples (2,000 so far); seeds are recorded.

**2026-10-07, date audit of the paper sets (post hoc check, no model call).**
- *Attempted second set (`epmc-2026-10`), abandoned before any selection or item.* Europe PMC
  listed 720 eligible papers with `FIRST_PDATE` 2026-10-06 or 10-07. None had an abstract in the
  search index (the PubMed record was not yet attached), and 640 carry an earlier publication date
  in their own article XML (580 in September). For records without a PubMed record,
  `FIRST_PDATE` is the archive date, not the publication date. Only 80 are truly from 2026-10-06
  onward, 9 with a labelled conclusion. No draw was made and no item written. The candidate file
  and `fetch_epmc_b.py` are kept. A clean set needs a later fetch.
- *Rule added for any future paper set*: every publication date in the article XML must fall
  inside the window; papers failing this are excluded before the draw.
- *The September set passes that rule.* Of its 450 selected papers, 449 have an article-XML date
  and in all 449 the earliest one equals Europe PMC's `first_pdate`; none is earlier. One paper
  (PMC13590461, `first_pdate` 2026-09-20) returned no full-text XML and is unverified. The
  date-restricted sensitivity analysis in the correction above therefore stands.

**2026-10-08, reporting choice (SN): local cost quoted at three on-demand list prices** per A100
80 GB hour, AWS as the reference (p4de.24xlarge, US$27.447 per 8-GPU hour, from a public price
tracker dated 2026-10-08 because AWS's own page is script-rendered), Lambda (US$3.99, A100 SXM,
2026-10-08) and RunPod (US$1.59, Secure Cloud PCIe, page dated 2026-09-27). Page reads only; no
account of SN's was used. Hosted cost unchanged (input tokens at the rate in `run_hosted.py`).

**2026-10-12, human check of the post-release answer key (pre-specified in the 2026-09-30 entry).**
SN marked the 45 `sn_fields` items blind to the key, one at a time in chat between 2026-10-08 and
2026-10-12, seeing title, results, the authors' conclusion verbatim and the question
(`results/annotations/epmc-check-marks.jsonl`). The key file was opened only after the 45th mark.
43 marked, 2 skipped (items 26 and 33). **Agreement 38 of 43 (88.4%), Cohen's kappa 0.77** over
yes/no/maybe (SN: 24 yes, 17 no, 2 maybe; key: 26, 16, 1). The five disagreements were adjudicated
by SN against the authors' text (`results/annotations/epmc-check-rulings.jsonl`): the key stood in
four (items 10, 21, 22, 40: two hedged-language differences, two slips), and one question (item 9,
PMC13613428, a hypothesis-only Mendelian randomisation conclusion) was ruled ambiguous. That item is
**excluded from `epmc2026_sn`** (post-hoc exclusion in the loader, `datasets.py`); the main set is
untouched. No key was changed. Two notes on agreeing items (4, 8) flag loose question wording and
are kept with the marks. The check sample is SN's fields, not a random draw, as stated.

**2026-10-12, before any draw or item: top-up of the `sn_fields` check to 50 marked items (SN's
request, a presentation choice; it changes no result).** After the check, 42 marked items are kept
(43 minus the excluded PMC13613428) and 2 are unmarked. Procedure, fixed now: the pool is every
paper from the 2026-09-30 candidate fetch (`candidates.jsonl`) with a labelled conclusion, in SN's
fields (the frozen `SN_FIELDS` pattern), not drawn on 2026-09-30 and not a title-matched preprint;
a fresh seeded order (seed 20261012, `topup_epmc.py`); papers are taken **in that order until 8
usable items exist**, every skip logged with its rule-4 reason. Items are written under the frozen
`plan/item-writing-rules.md` into `items-topup.jsonl` (the original `items.jsonl` and its hash are
untouched); SN marks them blind, one at a time, as before; all eight systems then answer them
(runners resume by item id, so only the new items run). The same post-release logic applies: the
papers come from the same 2026-09-11 to 09-26 window. Reported afterwards: agreement and kappa on
all marked items, and separately on the original 43.

**2026-10-12, top-up items frozen before SN marks them or any system sees them.**
`data/epmc-2026-09/items-topup.jsonl`, sha256
`7caf6136ac2a936d65d27fbf7a175a36ee064f339f227874bca6a8aacb9aa84a`. Eight items from top-up ranks
1 to 6, 8 and 15; achieved mix 6 yes, 2 no; every evidence sentence is verbatim in its paper's own
conclusion. One paper was opened and skipped under rule 4 (rank 7, PMC13607073: the conclusion only
calls for stewardship and further studies, so it fixes no yes/no answer; the null association sits
in the results), logged in `items-topup-skips.jsonl`. Ranks 9 to 14 were not opened: the order
reached eight usable items at rank 15 only because rank 7 was skipped, and ranks 9 to 14 were
taken only after rank 7 was skipped.

*Deviation from the procedure fixed earlier the same day, recorded rather than hidden.* The rule
said "take papers in this order until 8 usable items; log every skip". In practice the writer read
ranks 1 to 10 and 11 to 14 while looking for a replacement for the skipped rank 7, then wrote the
eighth item from rank 15. Ranks 9 to 14 were therefore passed over without a logged reason, so the
selection of the eighth item is not strictly in-order. Effect: one of the eight items comes from a
paper chosen among six that were read and not used, rather than the next usable paper in the seeded
order. The item itself is written under the frozen rules and its key is verbatim from the paper's
conclusion. Reported as a limitation of the top-up; the original 43-item check is unaffected.

**2026-10-12, top-up marked and compared: the human check now stands at 50 items.** SN marked the
eight new items blind on the same day, one at a time
(`results/annotations/epmc-check-marks-topup.jsonl`), and the key was opened only afterwards.
Top-up agreement 7 of 8; the one disagreement (T8, PMC13610256, "maybe" against a key of "yes",
hedged conclusion wording) was adjudicated by SN in favour of the key and logged with the others.
**Across all 50 marked items (42 of the original 43 after the ambiguous exclusion, plus 8): 45
agree, 90.0%, Cohen's kappa 0.80** (SN 29 yes / 18 no / 3 maybe; key 32 yes / 18 no). The original
subset alone: 38 of 42, 90.5%. No key was changed at any point. The items the systems answer are
unchanged for `epmc2026` (main); `epmc2026_sn` gains the eight top-up items once they are scored.

**2026-10-12, the eight top-up items answered by all eight systems.** Hosted Jev: 16 calls,
US$0.0005, two passes, no errors. The seven local systems ran on the GPU server (GPU 2) and on the
laptop for laya-mlx, two passes each, no errors; the runners resumed by item id, so no earlier item
was re-answered. `epmc2026_sn` is now 52 scored items (33 yes, 19 no); `epmc2026` (main, 328) and
every other set are unchanged. Repeatability on this set: 0 label flips for every system including
hosted Jev. *Process note:* the first attempt wrote no new answers because `items-topup.jsonl` had
been copied to the laptop's data root but not the GPU server's; the coverage check ("new items
answered: 0 of 8") caught it before any number entered a report, the file was copied and the run
repeated. Nimble-9B was initially left out of the queue (it runs from its own directory and
virtualenv) and was run separately once noticed.

**2026-10-12, the two skipped items marked on a second presentation: every one of the 52
`epmc2026_sn` items now carries SN's mark.** Items 26 (PMC13577331) and 33 (PMC13591337), skipped
on first presentation, were shown again the same day (`results/annotations/epmc-check-marks-second.jsonl`).
SN was still blind to the key; the agent presenting them was not, and item 26 was shown with the
question in simplified wording. Item 26: SN yes, key no; adjudicated by SN in favour of the key.
Item 33: skipped once more by accident, reissued, SN yes, key yes. **Agreement over all 52 items:
46 of 52 (88.5%), Cohen's kappa 0.77.** On first presentation only (50 items): 45 of 50 (90.0%),
kappa 0.80. Both are reported; the 52-item figure is the headline because it covers the whole set.
Across the whole check six disagreements were adjudicated, all in favour of the key; one further
item was excluded as ambiguous; no key was changed.

**2026-10-12, verification pass over the report scripts, and two corrections to the efficiency
table (written before the table is regenerated).** Before any number goes into prose, the headline
numbers were recomputed from the raw answer files with separate code that shares nothing with
`score.py`, `resample.py` or `compare8.py` (pairwise-count AUROC, own exact McNemar, own flip
count). Result: for all 14 sets and 8 systems, n, AUROC, accuracy at 0.5 and McNemar p agree with
`results/eight.csv` exactly (maximum absolute difference 0); the means of 14 agree; repeatability
agrees (314 Jev flips; 0 for every local system). `meta()` reproduces the published
DerSimonian-Laird fit of the BCG vaccine trials (mu -0.714, se 0.179; tau² 0.308 against 0.309,
inputs rounded to four decimals). Every scored id maps to a cluster. Coverage: every system
answered every loader item exactly once per pass with no errors.
Three things the pass found:
1. *GLiNER2.5-Decide's cost was double.* Its runner wrote one wall time for both passes run back
   to back (`RUN.json`, 4,650 s), and `efficiency.py` divided that by one pass of items. Its wall
   time per pass is half that. Error in my table of 2026-10-08, not in any accuracy number.
2. *Clef-flash's first pass was disturbed.* Median 0.077 s/item and p95 0.182 in pass 1 against
   0.053 and 0.063 in pass 2 (wall 2,704 s against 1,624 s). Every other system agrees between
   passes to within 3%. The server is shared; contention can only add time. The table used pass 1
   only, so Clef-flash looked about 40% slower and dearer than it is.
3. *Counts.* The raw files hold 29,738 answered items per pass: 29,685 in the 14 sets (28,063
   scored) plus 53 in `epmc2026_sn`, of which one (PMC13613428) was later excluded as ambiguous and
   eight were answered on 2026-10-12. The repeatability table counts all 29,738 pairs, because
   repeatability does not need a gold label; the efficiency table's "29,730" was typed into its
   header and predates the top-up.
Changes to `efficiency.py`, same rule for every system: (a) timings are shown for both passes;
(b) wall time and the local cost estimate use the faster pass, since noise on a shared server is
additive, and both walls are printed so the other figure can be derived; (c) where one wall time
covers both passes it is halved and marked; (d) the eight top-up items are left out of the timing,
because they were answered in a separate short run whose wall time is not in the run files;
(e) the item count in the header comes from the data. No accuracy, calibration or repeatability
number changes. The earlier per-1,000-item costs in `STATUS.md` and table S5 are superseded.

**2026-10-12, outcome of the verification pass, and reporting outputs added.** `compare8.py` and
`added_analyses.py` were run again from the raw answer files, twice: `results/report-eight.md`,
`results/eight.csv` and `results/report-added.md` came out byte-identical to the committed
versions both times (fixed seed, 10,000 resamples). The efficiency table was regenerated under the
rule written above: GLiNER2.5-Decide's cost per 1,000 items at the AWS price goes from US$0.149 to
0.075, Clef-flash's from 0.087 to 0.052; the other local systems move by 2% or less; hosted Jev is
unchanged. Reporting only, no analysis changed: the three scripts now also write the tables behind
their reports as unrounded CSV (`results/repeatability.csv`, `pooled.csv`, `heldout.csv`,
`transfer.csv`, `overlap.csv`, `efficiency.csv`); `make_supplementary.py` copies them to
Supplementary Tables S8 to S13; figures are drawn from those files in `figures/figures.qmd`
(R, ggplot2, SN's choice of tool on 2026-10-12) and saved as vector PDF. Every figure axis is
fixed and printed, and a guard in the code stops the render if a value falls outside its axis.

**2026-10-13, the date-subset sensitivity analysis extended to all eight systems (written before
it is run).** The correction of 2026-10-07 reported AUROC on papers by first publication date for
the four systems scored at that time (laya-mlx, GLiNER2.5-Decide, Nimble-9B, Jev). The same
analysis is now run for all eight, unchanged in definition, by a script so that it can be
regenerated (`date_subsets.py`, writing `results/date-subsets.csv` and `results/report-date-subsets.md`):
papers of `epmc2026` first published on or after 2026-09-16 (after Jev's release) and on or after
2026-09-20 (after laya-mlx's release), and the openFDA recalls reported after 2026-09-10 (the 70
"late" recalls of round 2, all reported after Jev's release), each beside the full set. AUROC with
a 95% percentile interval from 10,000 item resamples, seed 20261007; at or above 0.995 the number of
wrongly ranked pairs is given as well. Post hoc for every system. What it can and cannot show is
unchanged: an item counts as post-release only for a system released before it, which here means
Jev (both subsets, all 70 recalls) and laya-mlx (the later paper subset, the 50 recalls of
2026-09-23); for the other six systems these items postdate the base model only. No subset
postdates all eight systems. The subset from 2026-09-25 (19 papers, 2 "no") stays unreported.

**2026-10-13, second post-release paper set (`epmc2026b`): window and rules, written before the
candidate fetch.** Purpose: items that postdate the release of all eight systems (the last is
Decider v1.1, 2026-10-05). Reason it is run now: the full-text check of related work (2026-10-13)
found no study with post-release items, so this control carries more of the paper than before.
- *Window*: Europe PMC `FIRST_PDATE` 2026-10-06 to 2026-10-10. The end date leaves three days for
  the PubMed record to attach (the failure of the 2026-10-07 attempt).
- *Eligibility, cleaning, conclusion split, preprint exclusion and seeded draw*: the code of
  `fetch_epmc.py`, imported unchanged, as for the September set. As planned on 2026-10-07 the
  abstract is read from the article's own full-text XML for every paper of this set.
- *Date rule, as implemented*: a paper is excluded before the draw when any publication date in
  its article XML is earlier than 2026-10-06. Dates later than the window (issue or collection
  dates) do not exclude a paper: the claim tested is "published after the last release", and a
  later date cannot break it. This narrows the wording of the 2026-10-07 rule ("inside the
  window") to what the rule is for. Papers without full-text XML are excluded, since they cannot
  be checked.
- *Folder*: `data/epmc-2026-10-r2`. The abandoned candidate file of 2026-10-07 stays untouched.
- *Sizes*: fixed in the next entry, after the candidate count and before the draw. No second
  human check is planned: the question-writing procedure is the one SN checked on 52 September
  items, and that is stated as a limit.
- *Questions and key*: same frozen rules and wording as round 3 (question version 3); one yes/no
  question per paper, key = the authors' conclusion, papers skipped under rule 4; items frozen and
  hashed before any model call.
- *Runs and scoring*: all eight systems, two passes, same runners. `epmc2026b` is reported as its
  own set in the memorisation section. It does not enter the 14-set means, the pooled difference
  or any other analysis that was fixed on the 14 sets.

**2026-10-13, `epmc2026b`: candidate count and sizes, fixed before any selection or item.**
Fetched 2026-10-13 07:43 UTC: 2,265 candidates with `FIRST_PDATE` 2026-10-06 to 10-10. 1,848 (82%)
carry an earlier publication date in their own article XML and are excluded; every one of the
2,265 had readable XML. 417 remain (69, 97, 107, 96 and 48 per day), of which 95 have a labelled
conclusion.
- *Size*: all eligible papers, no draw (the `main` stratum only). The planned sizes of 250 and 45
  cannot be met; a census removes the sampling step. There is no `sn_fields` stratum (one eligible
  paper in those fields) and no second human check, as stated on 2026-10-13.
- *Preprint check by title*: as for the September set, each selected paper's title is searched
  among the preprints Europe PMC indexes, and a paper with a matching earlier preprint is
  excluded. The September check was run by hand and its code was not kept, so it is written down
  now (`preprint_title_check.py`): query `SRC:PPR` with the title's words, compare titles after
  lower-casing and stripping punctuation, match at a similarity of 0.85 or more (difflib ratio;
  the three September matches had 0.88 or more). Matches are written to `preprint_title_hits.json`
  with their similarity, and near misses from 0.70 are listed for reading.
- *If fewer than 60 scored items or fewer than 10 "no" keys result*, the window is extended once
  by later days, under the same rules, before any model call; otherwise the set is run as it is.

**2026-10-13, `epmc2026b` items frozen before any model call.**
`data/epmc-2026-10-r2/items.jsonl`, sha256
`fd26c24b7da577ce50e84da1f02484e7a39358d996934b2ccab58538d3237093`. Of the 95 eligible papers, 4 were
excluded for an earlier preprint found by title (similarity 1.00 each; PMC13642859, PMC13650027,
PMC13650099, PMC13652437), leaving 91. Items: 67 of 91 papers (55 yes, 11 no, 1 maybe); 24 skipped
under rule 4, each with its reason. The answer is stated in the systems' text for 64 of the 67.
Both thresholds of the previous entry are met (66 scored items, 11 "no" keys), so the window is not
extended.
- *How the items were written.* Three instances of the writer named in the rules
  (`claude-opus-5-5`) each wrote about 30 items from the rules file and eleven September examples,
  without web access. A fourth pass by the same model (this session) read every item against its
  conclusion and changed three: PMC13650091 (a factor screen; the only fixed question was whether
  any factor mattered) and PMC13650269 (a descriptive checklist keyed "no" without a tested
  contrast, against rule 3) became skips, and PMC13647361 was re-asked directly (is the
  neutrophil-to-lymphocyte ratio the best single predictor: yes) in place of a "no" item built
  around a claim the authors did not make. Before that pass the count was 55 yes, 13 no, 1 maybe.
- *Mechanical checks, all passed:* one record per selected paper; every evidence string is an
  exact substring of that paper's conclusion; no question matches a conclusion sentence at a
  similarity of 0.8 or more; no "no" item is a reworded negation.
- *Not done, and stated as a limit:* no human has checked these keys. The writers flagged 17 items
  as judgement calls in their reports (single-arm feasibility studies keyed "yes" on the authors'
  wording, conclusions that support the key indirectly); they are kept as written unless listed
  above. 83% of scored keys are yes.
- *Runs:* all eight systems, two passes, same runners and frozen PubMedQA wording; the GPU server
  for six systems on whichever of GPUs 1, 3, 2 is free, the laptop for laya-mlx, the vendor API
  for Jev. Scoring by `paper_set_b.py`, which first asserts that every system answered every item
  once per pass.

**2026-10-13, `epmc2026b` answered and scored.** All eight systems, two passes, no errors; hosted
Jev 134 calls. The six GPU systems ran on GPU 1 of the server (GPU 2 was in use by another user;
GPU 1 was idle), laya-mlx on the laptop. `paper_set_b.py` asserted before scoring that every system
answered each of the 67 items exactly once per pass. Result on the 66 scored items (55 yes, 11 no;
605 yes/no pairs): Jev, Decider, InnerJev, Clef, Clef-flash and Nimble-9B rank every pair correctly
(AUROC 1.000); accuracy at 0.5 is 100% for Jev and the three 27B models and 98.5% for the two 9B
models (one item each). GLiNER2.5-Decide 0.940 [0.845, 1.000], laya-mlx 0.689 [0.526, 0.838]. No
label changed between passes for any system, hosted Jev included (0 of 67). Reported in
`results/report-epmc2026b.md` and Supplementary Table S15; not part of the 14-set analyses.
*Reading, fixed here:* the set removes "seen before release" as an explanation for these systems on
this task; it is small (11 "no" keys), easy (answer stated in the abstract for 64 of 67 items, 83%
yes keys), its key is unchecked by a human, and at the ceiling it cannot separate the systems.

**2026-10-13, reporting addition for the figures (SN's request; descriptive, no analysis changed).**
The overview radar is redrawn per data set with a combined panel, and with time and cost as axes.
`efficiency.py` therefore also writes `results/per-set-efficiency.csv`: per set and system, the
median and mean seconds per item of the faster pass, the label flips between the two passes, and
the cost per 1,000 items. Per-set cost for a local model is the summed item time of the faster
pass at the AWS list price (model loading is not included, unlike the whole-run figure in Table
S5); for hosted Jev it is that set's input tokens at the vendor's price. laya-mlx has no cost
estimate, so the per-set radars show hosted Jev and the five open models of 9B or more. Axes keep
fixed, printed ranges; a guard stops the render if a value falls outside its axis.

**2026-10-13, two corrections to the entry above, before the table is used.** (1) Per-set local
cost is taken from the *median* item time, not the summed time: one item per run carries a one-off
start-up cost (Decider's kernel compilation, about 100 s), which a sum spreads over a small set
(it put Decider at US$0.21 per 1,000 items on the 328-item paper set). (2) `epmc2026b` was answered
in a separate short run on 2026-10-13 and, like the top-up items, is left out of the whole-run
timing table (Table S5); with it included the table changed, which is how this was noticed. Table
S5 is unchanged from the committed version.

**2026-10-13, correction of the correction above (my error, checked against the item times).**
Point (1) gave a wrong reason. Decider's US$0.21 per 1,000 items on the paper set is real: the
abstracts are long and the 27B models take 0.22 s per item there (median 0.223 s, mean 0.223 s),
against 0.11 s on short sentences. No item time contains the kernel compilation; the slowest
single items are two of about 9 s in the FDA recalls. The median is kept for the per-set cost
because it is robust to such rare slow items, and it differs from the mean by a few percent at
most. Point (2) stands.

**2026-10-13, one descriptive analysis added after the checklist self-assessment (post hoc for all
systems; written before it is run).** Item C2 of the Tang and Zheng checklist asks for accuracy
among the highest-confidence examples, by task. `confidence_bands.py`: per set and system, with
confidence = max(p, 1 - p) on the first pass, accuracy at the 0.5 threshold among the 10%, 25% and
50% most confident scored items and among all, with the number of items in each band and the
lowest confidence in it; ties at the band edge are all kept, so a band can hold more than its
nominal share. No interval and no test: it is a description of how accuracy moves with confidence,
to be read beside the calibration results, and it goes to a supplementary table. Not run on
`epmc2026b` or `epmc2026_sn`.

**2026-10-22, follow-up work after the preprint is frozen (SN's request; nothing here changes v1).**
Written and committed before any step below is run. Results go to later versions only.

*1. Human check of the `epmc2026b` answer key.* All 67 answered items (55 yes, 11 no, 1 maybe) go
on a blinded sheet in seeded random order (seed 20261022), in the format of the 2026-09-30 check of
`epmc2026_sn`: title, journal, PMCID, the abstract with its conclusion, the frozen question; the
rater writes yes, no or maybe. Key withheld in `data/epmc-2026-10-r2/check-sheet-key.json`. Rater:
SN, blind to the key. Measures: agreement and Cohen's kappa against the key on the items the rater
answers, on first presentation; disagreements are adjudicated afterwards and logged; no key is
changed without a dated entry. Builder: `make_check_sheet_b.py`.

*2. Medical SOMs, post hoc, reported separately.* Found 2026-10-22 through a bookmark about CS1
(arXiv:2610.27099), whose weights are not released. Systems: MedDecider-4B, -9B, -27B and -31B
(lion-ai; LoRA adapters on Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B-it; CC BY-NC 4.0;
released 2026-10-06) and BioDecision-4B v2 (lighteternal; full model on Qwen3.5-4B; research-only
licence; pinned revision updated 2026-10-18). Revisions and base models pinned in
`gpu-server:~/system-one-eval-models/PINS_medical.json`. They do not meet this paper's inclusion
rule (licence, and BioDecision's revision postdates the cut-off), so they are never pooled with the
eight systems and never enter the v1 analyses.
- Interface, no wording change. MedDecider through its shipped `meddecider_infer.py`:
  `decide(state, instructions, [criteria true, criteria false], qtype="noul")`, both option orders
  averaged and the shipped temperature, as shipped; P(yes) is the probability of the first option;
  the state is serialised with `json.dumps` as the shipped code does. BioDecision through its
  shipped `Decider.decide` (vLLM) with the frozen Noul request body as sent to the hosted model,
  `consistency` off as served. Same frozen questions (`questions3.lookup`), two identical passes.
- Sets, in this order: pubmedqa, epmc2026, epmc2026_sn, epmc2026b, phee; then the other nine sets
  if GPU time allows.
- Measures as for the eight systems: AUROC with the cluster bootstrap, the paired difference to Jev
  on the same items, accuracy at 0.5, ECE, label flips between the passes.
- Contamination (rule 6), before scoring: BioDecision publishes its training data
  (`lighteternal/biodecision-v2-data`, revision e6ec06061e20); `probe_contamination.py` over all
  sets, reported either way. MedDecider's training mix is not published, so no probe is possible;
  stated as such. Base-model pre-training is not inspectable.
- Compute: gpu-01, one idle GPU among 1, 3 and 2 (never 0), batch size 1, under nohup; one venv per
  model family, as for the other systems.

**2026-10-22, BioDecision contamination probe (rule 6), before any BioDecision output is scored.**
`probe_contamination.py` scans the whole searched text once per span, which on BioDecision's 3.6 GB
training dump would take many hours. `probe_contamination_grep.py` uses the same spans in one pass,
with a whole-word match (slightly stricter than the original; see its docstring). Searched:
`lighteternal/biodecision-v2-data` at revision e6ec06061e20 (train, calibration, dev, benchmark,
benchmark_new; text columns dumped to plain text). Result (`results/probes-grep-...json`): pubmedqa
864 of 1,000 items found, openfda 535 of 1,360, phee 763 of 882, wcb_stance and wcb_forward 1 each,
every other set 0, including all three post-release paper sets. The training data lists the sources
pubmedqa_labeled, fda_enforcement and phee. Consequence, fixed now: BioDecision's scores on pubmedqa,
openfda and phee are reported as contaminated and are not compared with any system; its post-release
paper sets (epmc2026, epmc2026_sn, epmc2026b) are the clean comparison. MedDecider publishes no
training data; no probe is possible.

**2026-11-05, Figure 3 axes for speed and cost (presentation only; no number changes).** SN's
request after reading the radar: the time and cost axes ran from the worst value at the centre to 0
at the edge, which reads backwards even though the outer ring was the better end. Both are now shown
as throughput, so that higher is outward like the other four axes: items per second (1 / median
seconds per item, range 0 to 20) and thousand items per US$ (1 / US$ per 1,000 items, range 0 to 70).
The combined panel takes the mean of the per-set reciprocals. The reciprocal compresses the
differences among the local models and widens Jev's cost lead; Figure 4 and Supplementary Tables S5
and S16 keep the untransformed seconds and dollars. Caption updated to match.

**2026-11-13, epmc2026b key check: marking page instead of the text sheet (format only).** SN marks
in `make_check_page_b.py`'s page (same 67 items, same seeded order and item numbers as the text
sheet, same instructions, one item per screen, no key in the page). Marks are read from the page;
measures and adjudication as in the 2026-10-22 entry.

**2026-11-16, AUROC on the hand-checked papers (post hoc, after all results).** SN's request while
building the conference poster: report the systems on the papers whose key a human checked, beside
the language-model key, all and after release. `human_checked_subset.py` scores all eight systems on
`epmc2026_sn` (the 52 `sn_fields` papers SN marked blind, minus the item ruled ambiguous; every
disagreement was adjudicated for the key, so the key there is human-confirmed), all 52 and the 28 first
published 2026-09-16 or later (after Jev's release), with the method, bootstrap and seed of
`date_subsets.py`. Writes `results/human-checked-subset.csv`; fact sheet J27 and J28. The secondary
`sn_fields` measure was pre-specified on 2026-09-30; the post-release cut on it is post hoc.

**2026-11-19, does a Qwen base make a SOM agree more with Jev? (post hoc, exploratory, after all
results).** SN's question after third-party fingerprinting (Hume; Oumi blog, 19 Oct) suggested Jev may
sit on a Qwen-family base (unconfirmed; TypeSafe discloses nothing). Five of the seven v1 open SOMs are
Qwen-based, so the error overlap of Section 4.6 could partly reflect a shared base. The cleanest
contrast available without new runs is MedDecider (one maker, one recipe): MedDecider-27B on
Qwen3.8-27B against MedDecider-31B on Gemma-4-31B-it, both already scored (2026-10-22 entries).
`base_family_overlap.py`, on every set of `compare_medical.py` on which Jev made at least 20 errors at
0.5 (the rule of Section 4.6): per system, (1) share of Jev's errors the system also gets wrong, with
the share expected under independence, (2) Cohen's kappa on the two error indicators, (3) Spearman
correlation of the system's probability with Jev's, (4) label agreement with Jev at 0.5; and the
paired difference Gemma-31B minus Qwen-27B for each, with the cluster/item bootstrap of
`resample.py` (10,000 resamples, seed 20261119). Decider 27B and InnerJev (Qwen, v1) are shown for
reference. Reading fixed now: a Qwen-base effect predicts higher overlap, kappa, correlation and
agreement for MedDecider-27B than for MedDecider-31B at similar AUROC; intervals that include zero
mean no evidence either way. Descriptive only for the v1 contrast of Qwen against the two sub-1B
encoders (laya-mlx, GLiNER2.5-Decide), which is confounded by size and accuracy and is not used to
answer the question. MedDecider is outside the v1 inclusion rule and its training data are not
published, so PubMedQA exposure cannot be checked; it applies to both sizes alike. Never pooled with v1.

**2026-12-09, Supplementary Table S1: regulated, sensitive and memorisation-control columns
(presentation only; no number changes).** SN's request: the paper says "nine regulated or sensitive
domains" while S1 lists 15 sets, so each set is now labelled by the kind of real-world text it stands
for (all sets used here are public). Regulated: content or handling set by law or a regulator.
Sensitive: in real use carries personal, confidential or security-relevant information. Not mutually
exclusive. Memorisation control: items published after model release. Result: 8 regulated or sensitive
domains in 12 of the 14 scored sets; biomedical literature (PubMedQA, epmc2026; and epmc2026_sn) is neither, and the two
Europe PMC sets plus the late openFDA recalls are memorisation controls.

**2026-12-09, Supplementary Table S19: studies published after the freeze (literature list, no
analysis).** SN wants a clean outlook paragraph; the list of studies that appeared between the freeze
(13 October 2026) and 9 December 2026 moves from the text into `supplementary/table-S19-studies-after-freeze.csv`
(hand-written from the two field scans in the context repo, notes of 2026-11-13 and 2026-12-09; one line
per study; findings as reported by the sources, not verified by re-analysis).

**2026-12-09, Figure 6 (memorisation control): a figure of numbers already reported, no new analysis.**
SN asked twice for a figure in the memorisation section. `figures/figures.qmd` gains a `fig6` chunk: the
poster's memorisation panel at manuscript size (AUROC on all items against items published after
release; FDA recalls, articles with an LLM-written key, articles with a human-reviewed key), from
`results/date-subsets.csv`, `results/epmc2026b.csv` and `results/human-checked-subset.csv`. The
human-checked subset files of the 2026-11-16 entry are committed with it.

**2026-12-09, repository tidied before it is made public (housekeeping; no analysis or result changed).**
SN's request: no lingering scripts or stray files. Every tracked file and every script was checked against
this plan, the README, `AGENTS.md`, `models/MODELS.md` and the imports of the other scripts. Removed:
- `models/build_env_bio2.sh` (tracked; `git rm`, so history keeps it): the second of three attempts at the
  BioDecision environment (vllm with the cu128 torch backend). `models/build_env_bio3.sh` rebuilt the same
  environment from the vllm 0.32.0+cu129 wheel, which is the stack `models/MODELS.md` records for the runs.
  Nothing referenced the file and no result was produced in the environment it builds.
- `__pycache__/` (untracked, gitignored): Python bytecode.

No other file was removed. Scripts that a later one supersedes stay because a reported number or file comes
from them: `compare.py` and `compare3.py` (round 1 to 3 reports), `probe_contamination.py` (the probes run
before 2026-10-22), `make_check_sheet_b.py` (the builder of the 2026-10-22 entry; it writes the withheld key
file), and `models/build_envs_medical.sh` (the MedDecider environment). `.gitignore` gains patterns for bytecode, R and Quarto session files, logs and
editor files; no tracked file matches them. The README gains an index of every script by stage. Checked
afterwards: all 47 Python files compile; no remaining file refers to the removed script;
`make_supplementary.py` rewrites Supplementary Tables S1 to S17 byte for byte, and nothing under `results/`
or `supplementary/` changed.

**2026-12-09, Figure 7 (accuracy of the most confident answers): a figure of numbers already
reported, no new analysis.** SN asked for a figure for the paragraph on the most confident answers in
Results 4.4. `figures/figures.qmd`, chunk `fig7`, reads `results/confidence-bands.csv` (the
descriptive analysis of the 2026-10-13 entry, Supplementary Table S17) unchanged: per system, one
point per data set, accuracy at the 0.5 threshold over all scored items (x) against accuracy among
the 10% most confident items (y), with the diagonal of equal accuracy. Points more than 0.10 below
the diagonal are labelled with the data set. No interval, no test, no new number.

**2026-12-09, Supplementary Table S20: the Tang and Zheng checklist (moved from Appendix A of the
manuscript; no analysis).** SN asked for the self-assessment against the 14-item checklist as a
supplementary table instead of an appendix. `supplementary/table-S20-checklist.csv` is written by
hand from Appendix A of the manuscript, unchanged in content; the section numbers follow the
manuscript after its related work was merged into the Introduction (Methods 2, Results 3), and item
C2 also names Figure 7. Not produced by `make_supplementary.py`.

**2026-12-10, the main analysis now covers 13 core data sets; the September paper set becomes a
control set (post hoc, decided by SN after seeing the results).** SN decided that the paper counts 13
core data sets and three control sets for memorisation, which follow the format of PubMedQA with
questions written for this study. The three control sets are named PubMed post-base (`epmc2026`, 323
scored items), PubMed post-SOM (`epmc2026b`, 66) and PubMed human-reviewed (`epmc2026_sn`, 52). Until
today `epmc2026` was the 14th set of the main analysis. It now leaves the means, the pooled
difference, the Holm correction, the threshold and transfer analyses, the error overlap and the
accuracy by confidence, and is reported only as a control (`date_subsets.py`, Table S14, Figure 6).
What changed: every aggregate over the sets. Mean AUROC over 13 sets: Jev 0.928, Decider 0.930,
InnerJev 0.924, Clef 0.907, Nimble 0.896, Clef-flash 0.894, laya-mlx 0.691, GLiNER2.5-Decide 0.629
(over 14: 0.933, 0.935, 0.929, 0.914, 0.903, 0.901, 0.687, 0.642). Pooled difference to Jev: Decider
+0.001 (-0.012 to +0.013; over 14: +0.000, -0.010 to +0.011), InnerJev -0.005 (-0.016 to +0.006; over
14: -0.004, -0.014 to +0.005), Clef -0.019, Clef-flash -0.023, Nimble -0.028. Sets inside the margin:
10 of 13 for Decider, InnerJev and Clef (11 of 14), 9 of 13 for Clef-flash (10 of 14), 7 of 13 for
Nimble (8 of 14). Holm now runs over 13 tests per system and 91 comparisons (14 and 98). Sets with at
least 200 scored items: 10 (11), hence 90 ordered pairs in the threshold transfer (110). The
conclusions are the same: Decider and InnerJev match Jev on the pooled difference.
What did not change: every per-set number of the 13 core sets. `epmc2026` was the last set in
`compare8.py`, so the bootstrap stream of the 13 is the same; in `added_analyses.py` it is still drawn
in every loop and dropped afterwards (`DRAWN`), for the same reason. Checked against the tables of the
14-set run: `eight.csv` identical except the calibration slope at the 14th decimal place (2.5e-14),
`heldout.csv` identical to 6e-17, `transfer.csv`, `overlap.csv`, `confidence-bands.csv` and
`repeatability.csv` identical row for row, Table S18 identical byte for byte. The repeatability count
keeps its 29,738 items (the 13 core sets, PubMed post-base and PubMed human-reviewed), since all of
them were answered twice in the timed passes. The numbers of the three control sets (Tables S14 and
S15, the human-review agreement) are unchanged. Table S1 gains two columns, the name in the manuscript
and the role (core or control). Figures 1 to 5 and 7 are redrawn on 13 sets; Figure 6 keeps its data
and takes the new names. The descriptive part of `base_family_overlap.py` now takes its medians over
the 13 core sets (report only; not cited in the manuscript).

**2026-12-09, README and data provenance before the repository is made public (documentation only; no
analysis or result changed).** Two open items of the tidy above.
- *README.* The top section still described three systems and the headline of 2026-09-29. It now names
  the eight systems, the 14 data sets and the two further post-release article sets (`epmc2026_sn`,
  `epmc2026b`), with the headline copied from `results/factsheet.md` (A1, A2, B1 to B8, G1, G2, I1 to I3,
  J6). The Reproduce block gains the commands of the eight-system reports. The script index is unchanged.
- *`DATA.md` (new).* No script fetches the four round-1 sets, and their download of 2026-09-28 recorded
  no revision (`data/MANIFEST.v1.json` holds repository, config, split, columns and counts). `DATA.md` gives
  for each file the source, config, split, licence (from Table S1), item and label counts and sha256, and as
  revision the head of each Hugging Face repository on 2026-09-28, read from the public commit histories on
  2026-12-09 (`nguha/legalbench` `daec8237`, the revision `fetch_data.py` recorded two days later;
  `qiaojin/PubMedQA` `9001f285`; `deepset/prompt-injections` `4f61ecb0`). This revision is inferred from the
  dates, not recorded at download. `DATA.md` also lists the revisions `fetch_data.py` wrote to
  `data/MANIFEST.json` for the round-2 sets, which until now were only in the data folder.

No script, question, result or supplementary table changed. Checked afterwards: all 47 Python files
compile; `make_supplementary.py` rewrites Supplementary Tables S1 to S17 byte for byte.

**2026-12-09, machine-specific locations moved into `paths.py` before the repository is made public
(code tidy; no analysis or result changed).**

Three locations outside the repository were written into the scripts as paths on my machines. They are
now documented settings in `paths.py`, next to the data folder, each read from the environment or `.env`
and each defaulting to the value used for the published runs. `.env.example` lists them.

- *`MODELS`* (`SYSTEM_ONE_EVAL_MODELS`, default `~/system-one-eval-models`): model snapshots, virtualenvs
  and the pin files on the GPU server. Used by `run_clef.py`, `run_decider.py`, `run_innerjev.py`,
  `run_gliner.py`, `run_meddecider.py` and `run_biodecision.py`. The four `models/build_env*.sh` read the
  same variable from the environment with the same default.
- *`NIMBLE`* (`SYSTEM_ONE_EVAL_NIMBLE`, default `~/system-one-eval-nimble/nimble`): the Nimble checkout,
  used by `run_nimble.py`.
- *`SHEET`* (`SYSTEM_ONE_EVAL_SHEET`, default `~/Desktop/validation-sheet.txt`): the marked validation
  sheet, used by `compare_sheet.py`.

In the seven GPU runners `import paths` now comes before the pin file is read (before, it came after).
The path to the knowledge-base repository in `strictness_jobs.py` is left as it was (eligibility strand,
parked). The absolute paths inside `models/PINS_round1.json` and `models/PINS_medical.json` are records
of where the weights sat and are left as they were.

No model was run. Checked afterwards, with the settings unset: for every runner the lines up to the first
project import open the same pin file and leave the same import path and working directory as the version
before this change (compared on this machine with a stand-in home folder, not on the GPU server); the
defaults equal the old paths; `DATA` and `RAW` are unchanged; all 47 Python files compile;
`make_supplementary.py` rewrites Supplementary Tables S1 to S17 byte for byte.

**2026-12-10, data deposit prepared and the rebuild from it checked (no analysis or result changed).**

The raw model outputs and the items of the article sets were only in my data folder, so nobody else could
rebuild the tables. `make_deposit.py` (new) copies them into one folder with a checksum list and a zip, and
`DEPOSIT.md` (new) is its README.

- *In the deposit (221 files, 205 MB, 16 MB zipped).* Every raw output row of the 15 system folders (the
  eight systems, the second passes of laya-mlx and Nimble, the five post hoc medical models) with their run
  files; for `epmc-2026-09` and `epmc-2026-10-r2` the manifests, candidates, selection, preprint title
  checks, date check, items, top-up order and top-up items; `openfda-enforcement-2026.jsonl`; the two data
  manifests. The three item files match the checksums frozen above (2026-09-30, 2026-10-12, 2026-10-13); the
  build stops if they do not.
- *Left out.* The eleven third-party benchmark files (licences differ, three sources are non-commercial);
  the contamination probe outputs (they quote benchmark text and privacy policies with e-mail addresses);
  article full texts (`sample.jsonl`) and the working files of the item writing; the two check-sheet keys;
  `jev/strictness.jsonl` (eligibility strand, parked); the abandoned `epmc-2026-10` folder.
- *Screened.* No raw output row holds item text. No file in the deposit holds a home path, a host name, my
  name or a key. The only e-mail addresses are three inside FDA recall texts.
- *Checked: rebuild from the zip.* In a clean copy of the tracked files, with a data root made of the
  unzipped deposit plus the eleven benchmark files, I ran `score.py`, `compare.py` and `compare3.py` for
  rounds 1 to 3, the nine eight-system and post hoc scripts, `make_supplementary.py` and `factsheet.py`
  (about 12 minutes). Of the 61 committed files in `results/` and `supplementary/`, 56 came out byte for
  byte. The other five:
  - `results/eight.csv` and Table S8: the calibration `slope` differs in 86 cells, largest relative
    difference 1.8e-14. `results/heldout.csv` and Table S10: `ece_scaled` differs in 59 cells, largest
    relative difference 2.1e-15. Two runs today give identical files, so this is the numeric library build
    against the one of the original run, not the data. No reported digit changes.
  - `results/report-compare-v3.md` was written before the eight top-up items of 2026-10-12 and shows
    `epmc2026_sn` with 44 scored items; rebuilt, it shows 52. The committed file is left as it is. It is
    a three-system report of round 3 that the eight-system reports replace.
- *Checked: fetch.* `fetch_data.py` run into an empty data root fetched the seven round-2 files identical
  to the originals (about 7 MB; the source heads are still the revisions recorded on 2026-09-30). The
  same run returned 1,406 openFDA records against 1,360 on 2026-09-30, which is why the fetched file is in
  the deposit. `fetch_data.py` takes the head of each source, it does not pin the revision.
- *`factsheet.py` fixed.* It stopped with an error since Table S1 gained four columns (entry above,
  2026-12-09), because it read "items" and "gold yes" by position. It now reads them by column name. Run
  on the committed tables it reproduces `results/factsheet.md` except for the commit hash in the header
  line. `results/factsheet.md` is not rewritten.

Not done: the four round-1 files still have no fetch script; the deposit carries no licence yet and is
not uploaded.

**2026-12-12, publication branch brought up to the 13-core-set analysis (merge and README; no analysis or
result changed).** The branch with the README, `DATA.md`, `paths.py` and deposit work (entries of 2026-12-09
and 2026-12-10 above) had been cut before Figure 7, Table S20 and the 13-core-set analysis. `core-13-datasets`
is now merged into it. Two files conflicted. `factsheet.py`: both branches had made the same fix (Table S1
read by column name), and the line of `core-13-datasets` is kept. This plan: the entries of both branches
are kept word for word, those of `core-13-datasets` first, so the entries of 2026-12-09 and 2026-12-10 are
not in the order they were written. After the merge `results/` and `supplementary/` are identical to
`core-13-datasets`.

The README headline, which I had written from the 14-set fact sheet, now gives the 13-core-set numbers of
`results/factsheet.md` (A2, B1 to B8) and names the three control sets as the paper does. It also lists
Supplementary Tables S1 to S20 and seven figures, with the mapping to the figure numbers of the paper
(numbered there by first citation).

Checked afterwards: all 48 Python files compile; `make_supplementary.py` rewrites the supplementary tables
byte for byte; `factsheet.py` reproduces `results/factsheet.md` except for the commit hash in its header.
These ran with the system Python (3.13, numpy 2.4.4), because the project's `.venv` was no longer in the
main checkout. Not checked: the rebuild from the deposit (entry of 2026-12-10) has not been repeated
against the 13-core-set tables. The statement in that entry that 56 of 61 files came out byte for byte
refers to the 14-set tables.

History of all branches scanned again before the repository is made public (94 commits): no key, token or
password; `.env` never committed; no e-mail address in any file. Still in the files: the user name of the
GPU server inside the paths of `models/PINS_round1.json` and `models/PINS_medical.json` (14 lines), and
the host names `gpu-server`, `gpu-01` and `Isilon` in `models/MODELS.md` and this plan.

**2026-12-13, licence and citation of the data deposit (no analysis or result changed).** SN chose
CC BY 4.0 for the deposit and reserved its DOI on Zenodo (10.5281/zenodo.25160263; relayed by the
manuscript session). `DEPOSIT.md`, the README of the deposit, now gives the licence, the licences of
the Europe PMC abstracts (CC BY, checked on all 541 selected records) and of the openFDA file (US public
domain), and how to cite the deposit and the preprint. It also uses the manuscript's words: SOM and
dataset. The deposit was rebuilt with `make_deposit.py`; against the build of 2026-12-10 only its
`README.md` and `MANIFEST.tsv` differ, and every data file is identical.

**2026-12-13, the repository holds code only (no analysis or result changed).** SN's rule: GitHub
holds code, never data; small test data is the only exception. `results/` and `supplementary/` are no
longer tracked and are listed in `.gitignore`; the scripts write them as before and the files stay on
disk. The data (raw outputs, article datasets and SN's marks on the article answer key) go to the
data deposit, which the manuscript session now looks after; the supplementary tables ship with the
paper. Tables S19 and S20 are hand-written, so their only copies are on disk and in the history of the
local branches. `paths.py` gains `ANN`, the folder of the human marks, `<data root>/results/annotations/`
(unset data root: `./results/annotations/`, as before); `human_checked_subset.py` and `compare_sheet.py`
read the marks from there, and `make_deposit.py` copies the four `epmc-check-*` files into the deposit
(not `claude-annotator.json`, the model second rater of the eligibility strand). The pin records
`models/PINS_round1.json` and `models/PINS_medical.json` write the server's home directory as `~`
instead of the user name. README, `DATA.md` and the rebuild paragraph of `DEPOSIT.md` say where the
tables and reports now come from.

Checked: 48 Python files compile and the shell scripts parse; with the data root pointing at a copy
that holds the marks, `human_checked_subset.py` rewrites its two outputs unchanged,
`base_family_overlap.py` and `make_supplementary.py` rewrite every supplementary table byte for byte,
and `factsheet.py` reproduces the fact sheet except the commit hash in its header. The published
branch is one commit of this tree, so the untracked files are not in its history.

**2026-12-13, code licence (no analysis or result changed).** SN chose the MIT licence for the code.
`LICENSE` added and named at the end of the README; the data deposit keeps its own licence.

**2026-12-13, code published to two private repositories (no analysis or result changed).** With SN's
yes, the code-only snapshot (one commit, 0b44648, the tree of commit 1532d5b) was pushed as `main` to
GitHub, `shaman-narayanasamy/system-one-eval`, which is the maintained copy, and to the University of
Luxembourg GitLab, `uniluxembourg/Personalfolders/shaman.narayanasamy/system-one-eval`, a compliance
copy for the LCSB pre-publication check that is not maintained. Both are private until SN makes them
public with the preprint. The privacy audit of the snapshot flagged only the uni.lu commit e-mail,
which SN chose to keep. No remote is configured in the local repository; both pushes used the URL
directly.

**2026-12-14, README rewritten (no analysis or result changed).** At SN's request the README is now a
short guide: what the study is, where code, data and tables live, how to rebuild the results and rerun
the models, the layout, licence and citation. The headline numbers and the script tables were removed;
the numbers are in the paper.

**2026-12-14, install steps and citation file (no analysis or result changed).** Ahead of the LCSB
code check, which asks the README to say how to install and run the code, the README gains an Install
section (Python 3.12 environment from `requirements.lock.txt`, the R packages of the figures, `.env`),
and `CITATION.cff` names the code and the preprint with SN's ORCID.

**2026-12-15, preprint citation (no analysis or result changed).** The preprint is on arXiv
(arXiv:2612.22646, DOI 10.48550/arXiv.2612.22646, v1 of 14 Dec 2026). The README citation and
`CITATION.cff` now give the arXiv identifier and DOI.
