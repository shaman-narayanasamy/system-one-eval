"""Agreement on the 74-item blinded sheet: hosted Jev, local model, model annotator, and human.

Prints aggregates only (no per-item labels), so the human marking can stay blind.
Human marks are read from the sheet's `you:` lines; unmarked items are skipped.
"""
import json
import os
import re
from collections import Counter

import numpy as np

import strictness_jobs as S
from paths import ANN, RAW, SHEET

KEY = os.path.join(S.KB, ".ctg-cache", "validation-key.json")
HOSTED = f"{RAW}/jev/strictness.jsonl"
SHORT = {"wholly excluded": "W", "conditional": "C", "not an exclusion": "N"}


def item_rows():
    """Sheet item number -> row index in the 32,919 job list."""
    jobs = S.jobs()
    by = {}
    for i, j in enumerate(jobs):
        by.setdefault((j["nct"], j["topic"], len(j["text"])), []).append(i)
    original = json.load(open(S.ORIGINAL))
    out, ambiguous = {}, []
    for k in json.load(open(KEY)):
        hits = by.get((k["nct"], k["topic"], k["full_len"]), [])
        if not hits:   # full text never recovered for this item: match the original row instead
            hits = [i for i, o in enumerate(original)
                    if o["nct"] == k["nct"] and o["topic"] == k["topic"]
                    and o["label"] == k["label"] and o.get("conf") == k["conf"]]
        if len(hits) == 1:
            out[k["i"]] = hits[0]
        else:
            ambiguous.append((k["i"], len(hits)))
    return out, ambiguous, {k["i"]: SHORT[k["label"]] for k in json.load(open(KEY))}


def human_marks():
    marks, cur = {}, None
    for line in open(SHEET):
        m = re.match(r"\s*(\d+)\.\s+\[", line)
        if m:
            cur = int(m.group(1))
        m = re.search(r"you:\s*([WCN?])(?=\s|$)", line)
        if m and cur is not None:
            marks[cur] = m.group(1)
    return marks


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def agree(name_a, A, name_b, B, items):
    items = [i for i in items if A.get(i) not in (None, "?") and B.get(i) not in (None, "?")]
    if not items:
        return f"| {name_a} vs {name_b} | 0 | — | — |"
    a = [A[i] for i in items]; b = [B[i] for i in items]
    po = np.mean([x == y for x, y in zip(a, b)])
    return f"| {name_a} vs {name_b} | {len(items)} | {po:.1%} | {kappa(a, b):.2f} |"


if __name__ == "__main__":
    rows, amb, laya = item_rows()
    print(f"sheet items mapped to runs: {len(rows)} of 74; ambiguous: {amb}")
    hosted = {}
    if os.path.exists(HOSTED):
        H = {json.loads(l)["row"]: json.loads(l) for l in open(HOSTED)}
        hosted = {i: SHORT[H[r]["label"]] for i, r in rows.items() if r in H and "label" in H[r]}
    claude = {int(k): v for k, v in json.load(open(os.path.join(ANN, "claude-annotator.json")))["labels"].items()}
    human = human_marks()
    print(f"hosted labels available: {len(hosted)}; human marks: {len(human)}; model annotator: {len(claude)}")
    print()
    print("| pair | items | agreement | Cohen's kappa |")
    print("|---|---|---|---|")
    allitems = sorted(rows)
    for line in (agree("hosted Jev", hosted, "model annotator", claude, allitems),
                 agree("local model", laya, "model annotator", claude, allitems),
                 agree("hosted Jev", hosted, "local model", laya, allitems),
                 agree("hosted Jev", hosted, "human", human, allitems),
                 agree("local model", laya, "human", human, allitems)):
        print(line)
