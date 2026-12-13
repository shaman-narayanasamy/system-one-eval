"""Build the draft supplementary tables from the frozen sources, so they cannot drift from the code.

Table S2 is read from questions.py and questions2.py verbatim. Tables S1 and S3 combine the data
manifest and the pins in plan/analysis-plan.md with the hand-entered columns below; a cell that is
not yet checked against its primary source says "to verify". Table S4 recomputes the mechanical
checks on the post-release paper items. Numbering is flat (S1, S2, ...).

    .venv/bin/python make_supplementary.py      # writes supplementary/table-S*.csv
"""
import collections
import csv
import json
import os
import re

import datasets
import questions as Q1
import questions2 as Q2
from paths import DATA

OUT = "supplementary"
os.makedirs(OUT, exist_ok=True)
TV = "to verify"


def write(name, header, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


# --- Table S1: datasets -----------------------------------------------------------------------
# set: (domain, source, state fields shown, label mapped to yes / no, not scored for accuracy,
#       label origin as stated in the primary source (checked 2026-10-07), licence, citation)
S1 = {
    "sara": ("US tax law", "LegalBench `sara_entailment`, test (SARA v2)", "statute, facts, claim",
             "Entailment / Contradiction", "",
             "cases written by the dataset authors and vetted by a law professor for coherence and plausibility",
             "MIT (LegalBench task)", "Holzenberger, Blair-Stanek and Van Durme 2020, arXiv:2005.05257"),
    "contract_nli": ("contracts (NDA)", "LegalBench `contract_nli_confidentiality_of_agreement`, test", "clause",
                     "Yes / No", "",
                     "annotated on Amazon Mechanical Turk (workers paid US$18.31 per hour on average); 17 hypotheses on 607 NDAs",
                     "CC BY 4.0", "Koreeda and Manning 2021, arXiv:2110.01799"),
    "pubmedqa": ("biomedical literature", "PubMedQA `pqa_labeled` (1,000 expert-labelled items)",
                 "question, abstract (the `long_answer` conclusion is never sent)", "yes / no", "maybe (110)",
                 "the 1k expert-annotated instances of PubMedQA (the dataset card gives no annotator detail)",
                 "MIT (dataset card)", "Jin et al. 2019, arXiv:1909.06146"),
    "injection": ("AI security", "deepset `prompt-injections`, test", "message", "1 / 0", "",
                  "deepset; the dataset card states 'More Information needed' for the labelling method",
                  "Apache 2.0", "huggingface.co/datasets/deepset/prompt-injections"),
    "openfda": ("pharmaceutical, device and food regulation",
                "openFDA enforcement reports, report dates 2026-01-01 to 2026-09-30, one product per recall event and class",
                "product, reason", "Class I / Class II or III", "", "the regulator's own recall classification (21 CFR 7.3(m))",
                "US government data, public domain", "open.fda.gov"),
    "wcb_stance": ("central-bank communication", "World Central Banks, seed 5768, test", "sentence",
                   "hawkish / dovish", "neutral, irrelevant (1,424)",
                   "104 annotators in teams of four per bank, double-blind, pairwise disagreement resolution, then expert review",
                   "CC BY-NC-SA 4.0", "Shah, Sukhani, Pardawala et al. 2025, arXiv:2505.17048"),
    "wcb_forward": ("central-bank communication", "World Central Banks, seed 5768, test (same sentences)", "sentence",
                    "forward looking / not forward looking", "", "as `wcb_stance`", "CC BY-NC-SA 4.0",
                    "Shah, Sukhani, Pardawala et al. 2025, arXiv:2505.17048"),
    "privacy_qa": ("privacy policies", "LegalBench `privacy_policy_qa`, test (PrivacyQA)", "question, clause",
                   "Relevant / Irrelevant", "",
                   "questions crowdsourced from Mechanical Turk masters; relevance annotated by seven experts with legal training",
                   "MIT", "Ravichander et al. 2019, arXiv:1911.00841"),
    "privacy_entailment": ("privacy policies", "LegalBench `privacy_policy_entailment`, test (APP-350)", "clause, description",
                           "Correct / Incorrect", "",
                           "all 350 policies annotated by one author, a lawyer with data-privacy experience; two hired law students double-annotated 10% (Krippendorff alpha 0.78)",
                           "CC BY-NC 3.0", "Zimmeck et al. 2019, PoPETs 2019(3)"),
    "opp_third_party": ("privacy policies", "LegalBench `opp115_third_party_sharing_collection`, test (OPP-115)", "clause",
                        "Yes / No", "", "each policy annotated by three graduate students in law", "CC BY-NC",
                        "Wilson et al. 2016, ACL (P16-1126)"),
    "opp_retention": ("privacy policies", "LegalBench `opp115_data_retention`, test (OPP-115)", "clause", "Yes / No", "",
                      "each policy annotated by three graduate students in law", "CC BY-NC", "Wilson et al. 2016, ACL (P16-1126)"),
    "insurance": ("insurance", "LegalBench `insurance_policy_interpretation`, test", "policy, claim",
                  "A (covered) / B (not covered)", "C, ambiguous (59)", "crowd workers (Prolific), per the LegalBench task description",
                  "CC BY 4.0", "Guha et al. 2023, LegalBench"),
    "phee": ("pharmacovigilance", "PHEE, test", "sentence", "Adverse_event / Potential_therapeutic_event",
             "both event types (24)",
             "15 hired annotators, PhD students in computer science or medicine; two-stage annotation with cross-checking; trigger agreement F1 88.2; sentences from MEDLINE case reports (ADE and PHAEDRA corpora)",
             "MIT", "Sun et al. 2022, arXiv:2210.12560"),
    "epmc2026": ("biomedical literature, post-release",
                 "Europe PMC research articles first published 2026-09-11 to 2026-09-26, CC BY or CC0, no preprint; random draw",
                 "question, abstract without its conclusion", "yes / no", "maybe (5)",
                 "the authors' conclusion; question written by Claude (Table S4)", "CC BY or CC0 per paper", "this study"),
    "epmc2026_sn": ("biomedical literature, post-release",
                    "as `epmc2026`, drawn from microbiome, microbiology and bioinformatics papers for the human check",
                    "question, abstract without its conclusion", "yes / no", "maybe (1)",
                    "the authors' conclusion; question written by Claude (Table S4)", "CC BY or CC0 per paper", "this study"),
    "epmc2026b": ("biomedical literature, post-release (after all systems)",
                  "Europe PMC research articles first published 2026-10-06 to 2026-10-10, CC BY or CC0, no preprint; all eligible papers, no draw",
                  "question, abstract without its conclusion", "yes / no", "maybe (1)",
                  "the authors' conclusion; question written by Claude; key not human-reviewed (Table S15)",
                  "CC BY or CC0 per paper", "this study"),
}
# What kind of real-world text each set stands for (SN, 2026-12-09). All sets used here are public.
# Regulated: content or handling set by law or a regulator (statutes, regulator records, documents the
# law requires). Sensitive: in real use carries personal, confidential or security-relevant information,
# so it often may not leave the premises. The two are not mutually exclusive. Memorisation control:
# items published after model release, used to test whether scores depend on items seen in training.
# Name used in the manuscript and role (SN, 2026-12-10): 13 core data sets; the three paper sets are controls
# for memorisation, built in the PubMedQA format with questions written for this study.
PAPER_NAME = {"epmc2026": "PubMed post-base", "epmc2026b": "PubMed post-SOM", "epmc2026_sn": "PubMed human-reviewed"}
KIND = {
    "sara": ("yes", "no", "no", "US federal tax statutes"),
    "contract_nli": ("no", "yes", "no", "non-disclosure agreements are confidential by design"),
    "pubmedqa": ("no", "no", "no", "public research literature; same task format as the Europe PMC sets, which serve as controls"),
    "injection": ("no", "yes", "no", "attacks on AI systems; security-relevant"),
    "openfda": ("yes", "no", "yes", "recall notices issued under FDA regulation; the 70 recalls reported after Jev's release serve as a control"),
    "wcb_stance": ("yes", "no", "no", "official statements of monetary and supervisory authorities"),
    "wcb_forward": ("yes", "no", "no", "official statements of monetary and supervisory authorities"),
    "privacy_qa": ("yes", "no", "no", "privacy policies are required by data-protection law"),
    "privacy_entailment": ("yes", "no", "no", "privacy policies are required by data-protection law"),
    "opp_third_party": ("yes", "no", "no", "privacy policies are required by data-protection law"),
    "opp_retention": ("yes", "no", "no", "privacy policies are required by data-protection law"),
    "insurance": ("yes", "yes", "no", "regulated contracts; real claims carry personal data"),
    "phee": ("yes", "yes", "no", "mandatory drug-safety reporting; real case reports carry patient data"),
    "epmc2026": ("no", "no", "yes", "PubMed post-base: public research literature published after the release of every open SOM's base model"),
    "epmc2026_sn": ("no", "no", "yes", "PubMed human-reviewed: further articles of the same September window, none of them in PubMed post-base; answer keys human-reviewed"),
    "epmc2026b": ("no", "no", "yes", "PubMed post-SOM: published after the release of all eight systems; answer keys written by an LLM, not human-reviewed"),
}
rows = []
for name, (domain, source, state, mapping, unscored, origin, licence, cite) in S1.items():
    items = list(datasets.load(name))
    gold = collections.Counter(g for _, _, g in items)
    reg, sens, ctrl, note = KIND[name]
    rows.append([name, PAPER_NAME.get(name, ""), "control" if name in PAPER_NAME else "core", domain, reg, sens, ctrl, note,
                 source, state, mapping, len(items), gold[1], gold[0], gold[None], unscored, origin, licence, cite])
write("table-S1-datasets", ["set", "name in the manuscript", "role", "domain", "regulated", "sensitive", "memorisation control", "comment",
                             "source and split", "fields shown to the system", "labels mapped to yes / no",
                             "items", "gold yes", "gold no", "not scored for accuracy", "labels not scored", "label origin",
                             "licence", "citation"], rows)

# --- Table S2: the frozen questions, verbatim ------------------------------------------------
WORDING = {   # where the criteria wording comes from (comments in questions.py and questions2.py; plan Deviations)
    "sara": "the task's own term (entailed) from the LegalBench task description",
    "contract_nli": "the task's own hypothesis from the LegalBench README",
    "pubmedqa": "written for this study", "injection": "written for this study",
    "openfda": "recall class definitions, 21 CFR 7.3(m)",
    "wcb_stance": "World Central Banks annotation guide", "wcb_forward": "World Central Banks annotation guide",
    "privacy_qa": "LegalBench task description (PrivacyQA)", "privacy_entailment": "LegalBench task description (APP-350)",
    "opp_third_party": "LegalBench task description (OPP-115)", "opp_retention": "LegalBench task description (OPP-115)",
    "insurance": "LegalBench task labels (A covered, B not covered, C ambiguous)",
    "phee": "PHEE event types (Adverse_event, Potential_therapeutic_event)",
}
rows = []
for name in S1:
    q, version = (Q1.QUESTIONS["pubmedqa"], Q1.VERSION) if name.startswith("epmc") else Q2.lookup(name)
    rows.append([name, version, q["type"], q["instructions"], q["criteria"]["true"], q["criteria"]["false"],
                 "as `pubmedqa` (reused unchanged)" if name.startswith("epmc") else WORDING[name]])
write("table-S2-questions", ["set", "question version (hash)", "answer type", "instructions (verbatim)",
                              "criterion for yes (verbatim)", "criterion for no (verbatim)", "source of the wording"], rows)

# --- Table S3: systems ------------------------------------------------------------------------
write("table-S3-systems",
      ["id", "system", "maker", "access", "parameters", "base model", "licence", "version or revision", "released",
       "base model released", "where it ran"],
      [["jev", "Jev", "TypeSafe AI", "hosted API", "not disclosed", "not disclosed", "proprietary", "jev-1.13.0",
        "2026-09-15", "", "vendor API, 8 concurrent requests"],
       ["laya", "laya-mlx", "FP16 MLX port (aac6fef) of Laya by Convai Innovations, from commit c5d78730", "local", "0.4B",
        "ModernBERT-large", "Apache 2.0 (port and original)",
        "laya-mlx 0.2.0, weights aac6fef/laya-mlx @ 20aed815", "2026-09-19 (Laya weights 2026-09-18)", "2024-12-11", "Apple Silicon laptop"],
       ["gliner_decide", "GLiNER2.5-Decide", "Fastino Labs", "local", "340M", "DeBERTa-v3-large", "Apache 2.0",
        "5a7adf72a23b", "2026-09-28", "2021", "one A100 80 GB"],
       ["nimble", "Bespoke-Nimble-9B", "Bespoke Labs", "local", "9B", "Qwen3.5-9B (LoRA)", "Apache 2.0",
        "bd792f44ec8e, code 62076b4", "2026-09-24", "2026-02-27", "one A100 80 GB"],
       ["clef_flash", "Clef-flash", "Cloudflare", "local", "9B", "Qwen3.5-9B", "Apache 2.0", "17f0b0ad64ef",
        "2026-10-01", "2026-02-27", "one A100 80 GB"],
       ["clef", "Clef", "Cloudflare", "local", "27B", "Qwen3.8-27B", "Apache 2.0", "2f3de3dd85f3", "2026-10-01",
        "2026-08-05", "one A100 80 GB"],
       ["decider", "pplx-decider-v1.1-27b", "Perplexity", "local", "27B", "Qwen3.8-27B", "Apache 2.0", "3b45dead91df",
        "2026-10-05", "2026-08-05", "one A100 80 GB"],
       ["innerjev", "InnerJev-27B-Full", "Lin et al. (academic)", "local", "27B", "Qwen3.8-27B", "Apache 2.0",
        "3f229c41d97e, code 03470fb", "2026-10-02", "2026-08-05", "one A100 80 GB"]])

# --- Table S4: mechanical checks on the post-release paper items ----------------------------
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()   # noqa: E731
items = datasets._rows("epmc-2026-09/items")
sel = {r["pmcid"]: r for r in datasets._rows("epmc-2026-09/selected")}
kept = [r for r in items if r["answer"] is not None]
in_conclusion = sum(norm(r["evidence"]) in norm(sel[r["pmcid"]]["conclusion"]) for r in kept)
dates = json.load(open(f"{DATA}/epmc-2026-09/jats_dates_check.json"))
dated = [d for d in dates if d.get("jats")]
mix = collections.Counter((r["stratum"], r["answer"]) for r in items)
write("table-S4-paper-item-checks", ["check", "result"], [
    ["papers selected (main / SN fields)", f"{sum(r['stratum'] == 'main' for r in items)} / {sum(r['stratum'] == 'sn_fields' for r in items)}"],
    ["papers skipped under rule 4 (no question the conclusion fixes)", sum(r["answer"] is None for r in items)],
    ["items, main: yes / no / maybe", f"{mix[('main', 'yes')]} / {mix[('main', 'no')]} / {mix[('main', 'maybe')]}"],
    ["items, SN fields: yes / no / maybe", f"{mix[('sn_fields', 'yes')]} / {mix[('sn_fields', 'no')]} / {mix[('sn_fields', 'maybe')]}"],
    ["items whose recorded evidence sentence is found verbatim in the paper's conclusion", f"{in_conclusion} of {len(kept)}"],
    ["items whose answer is stated in the text the systems see", f"{sum(bool(r['stated_in_state']) for r in kept)} of {len(kept)}"],
    ["papers whose earliest publication date in the article XML equals the Europe PMC date",
     f"{sum(min(x for x, _ in d['jats']) == d['first_pdate'] for d in dated)} of {len(dated)} checked ({len(dates) - len(dated)} without XML)"],
    ["question-only control, hosted Jev (abstract blanked), AUROC", "0.62 (report-compare3-v3)"],
    ["human check of the answer key (SN, blind, all 52 SN-field items, 2026-10-08 to 10-12)",
     "agreement 46 of 52 (88.5%), Cohen's kappa 0.77; on first presentation 45 of 50 (90.0%), kappa 0.80; "
     "6 disagreements adjudicated, all for the key; 1 further item excluded as ambiguous; no key changed"],
])

# --- Table S5: efficiency (copied from results/report-efficiency.md, which efficiency.py writes) ---
eff = [l for l in open("results/report-efficiency.md") if l.startswith("| ") and not l.startswith("|---")]
hdr = [c.strip() for c in eff[0].strip().strip("|").split("|")]
write("table-S5-efficiency", hdr, [[c.strip() for c in l.strip().strip("|").split("|")] for l in eff[1:]])

# --- Table S6: contamination checks (plan entries of 2026-09-29, 09-30 and 10-07) --------------
write("table-S6-contamination", ["system", "training data published", "probe (eight-word item spans searched)", "result", "other evidence"], [
    ["Jev", "no", "not possible", "", "no training cutoff stated by the vendor"],
    ["laya-mlx", "no (Laya card names none)", "not possible", "", ""],
    ["GLiNER2.5-Decide", "no (card names none)", "not possible", "", ""],
    ["Nimble-9B", "yes (fine-tuning data, commit 62076b4)", "1,415 round-1 spans; 27,773 round-2 spans; 373 round-3 spans",
     "zero hits (positive control found)", "base model Qwen3.5-9B pre-training data not inspectable"],
    ["Clef, Clef-flash", "no", "not possible", "", "the vendor's own table reports ContractNLI, so that set was at least used for evaluation"],
    ["Decider v1.1", "no (rows unpublished); manifest names 349 sources",
     "manifest searched for our set names", "a source named `prompt-injections` (597 rows); no other set of ours named",
     "overlap with our 116-item injection set cannot be excluded"],
    ["InnerJev-27B", "yes (revision 479c0f1de407, 37 sources)", "29,337 spans across the 13 core sets and PubMed post-base",
     "9 of 82 ContractNLI items found verbatim (its sources include the ContractNLI training release); zero hits elsewhere",
     "ContractNLI AUROC 0.999 with and 0.998 without the 9 items"],
])

# --- Table S7: release dates against the post-release items (plan correction of 2026-10-07) ----
write("table-S7-release-dates", ["system", "released", "base model released", "post-release papers published after its release (of 323 scored)",
                                 "late FDA recalls after its release (of 70)"], [
    ["Jev (jev-1.13.0)", "2026-09-15", "not known", "190", "70"],
    ["laya-mlx", "2026-09-19 (Laya weights 2026-09-18)", "2024-12-11 (ModernBERT-large)", "89", "50"],
    ["Nimble-9B (pinned revision)", "2026-09-24", "2026-02-27 (Qwen3.5-9B)", "19", "0"],
    ["GLiNER2.5-Decide (pinned revision)", "2026-09-28", "2021 (DeBERTa-v3-large)", "0", "0"],
    ["Clef, Clef-flash", "2026-10-01", "2026-08-05 (Qwen3.8-27B); 2026-02-27 (Qwen3.5-9B)", "0", "0"],
    ["InnerJev-27B", "2026-10-02", "2026-08-05 (Qwen3.8-27B)", "0", "0"],
    ["Decider v1.1", "2026-10-05", "2026-08-05 (Qwen3.8-27B)", "0", "0"],
    ["(items)", "papers first published 2026-09-11 to 09-26; recalls reported 2026-09-16 (20) and 09-23 (50)", "", "", ""],
])

# --- Tables S8 to S17: the numbers behind the figures, copied unrounded from results/*.csv ------
# (written by compare8.py, added_analyses.py, date_subsets.py and paper_set_b.py; column names as in those scripts)
for number, source, title in [
    (8, "eight", "per-set-metrics"),            # per set and system: n, AUROC and interval, accuracy, Brier, ECE, slope, difference to Jev, McNemar
    (9, "pooled", "pooled-difference"),         # random-effects pooled AUROC difference to Jev and its sensitivity variants
    (10, "heldout", "heldout-thresholds"),      # accuracy at 0.5 and at the cross-validated cut; ECE before and after Platt scaling
    (11, "transfer", "threshold-transfer"),     # cut fitted on one set applied to another
    (12, "overlap", "error-overlap"),           # share of Jev's errors each open system also makes
    (13, "repeatability", "repeatability"),     # label flips between two identical passes
    (14, "date-subsets", "date-subsets"),       # AUROC on papers and recalls by date (date_subsets.py)
    (15, "epmc2026b", "second-paper-set"),      # papers published after all eight releases (paper_set_b.py)
    (16, "per-set-efficiency", "per-set-time-flips-cost"),   # per set: time per item, label flips, cost (efficiency.py)
    (17, "confidence-bands", "accuracy-by-confidence"),      # accuracy among the most confident items (confidence_bands.py)
]:
    rows = list(csv.reader(open(f"results/{source}.csv")))
    write(f"table-S{number}-{title}", rows[0], rows[1:])
