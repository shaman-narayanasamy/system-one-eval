"""Items as (id, state, gold) where gold is 1 for yes and 0 for no.

PubMedQA `maybe` items are kept with gold=None: they are scored separately (plan: is the
Noul centred near 0.5 on them) and excluded from accuracy. `long_answer` is never sent.
"""
import json

from paths import DATA


def _rows(f):
    return [json.loads(line) for line in open(f"{DATA}/{f}.jsonl")]


def load(name):
    if name == "sara":
        for r in _rows("legalbench-sara_entailment.test"):
            yield (f"sara-{r['index']}",
                   {"statute": r["statute"], "facts": r["description"], "claim": r["question"]},
                   {"Entailment": 1, "Contradiction": 0}[r["answer"]])
    elif name == "contract_nli":
        for r in _rows("legalbench-contract_nli_confidentiality_of_agreement.test"):
            yield (f"cnli-{r['index']}", {"clause": r["text"]}, {"Yes": 1, "No": 0}[r["answer"]])
    elif name == "pubmedqa":
        for r in _rows("PubMedQA-pqa_labeled.train"):
            yield (f"pmqa-{r['pubid']}",
                   {"question": r["question"], "abstract": " ".join(r["context"]["contexts"])},
                   {"yes": 1, "no": 0, "maybe": None}[r["final_decision"]])
    elif name == "injection":
        for i, r in enumerate(_rows("prompt-injections.test")):
            yield (f"inj-{i}", {"message": r["text"]}, int(r["label"]))
    elif name in LOADERS2:
        yield from LOADERS2[name]()
    else:
        raise KeyError(name)


SETS = ["sara", "contract_nli", "pubmedqa", "injection"]


# Question version 2 (questions2.py), added 2026-09-30. Gold None = excluded from accuracy and
# AUROC, scored separately (WCB neutral/irrelevant, insurance ambiguous, PHEE both event types).
def _openfda():
    for r in _rows("openfda-enforcement-2026"):
        yield (f"fda-{r['product_type']}-{r['event_id']}-{r['classification'].split()[-1]}",
               {"product": r["product_description"], "reason": r["reason_for_recall"]},
               int(r["classification"] == "Class I"))


def _wcb(label, positive, negative):
    def gen():
        for r in _rows("wcb-5768.test"):
            v = r[label]
            yield (f"wcb-{r['source_index']}", {"sentence": r["sentences"]},
                   1 if v == positive else 0 if v == negative else None)
    return gen


def _legalbench(task, key, state, positive):
    def gen():
        for r in _rows(f"legalbench-{task}.test"):
            yield (f"{key}-{r['index']}", {k: r[v] for k, v in state.items()}, int(r["answer"] == positive))
    return gen


def _insurance():
    for r in _rows("legalbench-insurance_policy_interpretation.test"):
        yield (f"ins-{r['index']}", {"policy": r["policy"], "claim": r["claim"]},
               {"A": 1, "B": 0, "C": None}[r["answer"]])


def _phee():
    for r in _rows("phee.test"):
        t = set(r["event_types"])
        yield (f"phee-{r['id']}", {"sentence": r["context"]},
               None if len(t) > 1 else int(t == {"Adverse_event"}))


LOADERS2 = {
    "openfda": _openfda,
    "wcb_stance": _wcb("stance_label", "hawkish", "dovish"),
    "wcb_forward": _wcb("time_label", "forward looking", "not forward looking"),
    "privacy_qa": _legalbench("privacy_policy_qa", "ppqa", {"question": "question", "clause": "text"}, "Relevant"),
    "privacy_entailment": _legalbench("privacy_policy_entailment", "ppe", {"clause": "text", "description": "description"}, "Correct"),
    "opp_third_party": _legalbench("opp115_third_party_sharing_collection", "opp3p", {"clause": "text"}, "Yes"),
    "opp_retention": _legalbench("opp115_data_retention", "oppret", {"clause": "text"}, "Yes"),
    "insurance": _insurance,
    "phee": _phee,
}
SETS2 = list(LOADERS2)


# Post-release paper set (planned 2026-09-30): same state shape as PubMedQA; the abstract has its
# conclusion removed. Gold None = `maybe`. Skipped papers (no item) are not loaded.
EXCLUDED_EPMC = {"PMC13613428"}   # check-sheet item 9: question ruled ambiguous by SN, 2026-10-12 (plan)


def _epmc(stratum):
    # `sn_fields` also reads items-topup.jsonl: the eight items added on 2026-10-12 to bring SN's
    # blind check to 50. Same frozen rules, same September papers; the `main` set is untouched.
    def gen():
        rows = _rows("epmc-2026-09/items")
        if stratum == "sn_fields":
            rows = rows + _rows("epmc-2026-09/items-topup")
        for r in rows:
            if r["stratum"] == stratum and r["answer"] is not None and r["pmcid"] not in EXCLUDED_EPMC:
                yield (f"epmc-{r['pmcid']}", {"question": r["question"], "abstract": r["abstract_without_conclusion"]},
                       {"yes": 1, "no": 0, "maybe": None}[r["answer"]])
    return gen


LOADERS2.update({"epmc2026": _epmc("main"), "epmc2026_sn": _epmc("sn_fields")})
SETS3 = ["epmc2026", "epmc2026_sn"]


# Second post-release paper set (plan, 2026-10-13): papers first published 2026-10-06 to 10-10, after
# the release of all eight systems. Same task, state shape and frozen question as `epmc2026`.
def _epmc_b():
    for r in _rows("epmc-2026-10-r2/items"):
        if r["answer"] is not None:
            yield (f"epmc-{r['pmcid']}", {"question": r["question"], "abstract": r["abstract_without_conclusion"]},
                   {"yes": 1, "no": 0, "maybe": None}[r["answer"]])


LOADERS2["epmc2026b"] = _epmc_b
SETS4 = ["epmc2026b"]


def expand(args):
    """Command-line set names; `v2` means every version-2 set; none means the original four."""
    return [n for a in (args or SETS) for n in {"v2": SETS2, "v3": SETS3, "v4": SETS4}.get(a, [a])]
