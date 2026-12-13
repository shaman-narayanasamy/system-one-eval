"""Rebuild the exact job list of the 2026-09-21 strictness run (kb-management/eligibility_strictness.py).

Same corpus, same parser, same year filter, same topic regexes, same order. The only change is
that the FULL criterion text is kept (the original sent the first 400 characters and stored 160).
Read-only use of the kb-management repository.
"""
import json
import os
import sys

KB = os.path.expanduser("~/Work/repositories/kb-management")
sys.path.insert(0, KB)
import criteria_tree as CT                     # noqa: E402
from eligibility_strictness import COMPILED, QUESTION   # noqa: E402

CORPUS = os.path.join(KB, ".ctg-cache", "onc-2008-2024-2000.json")
ORIGINAL = os.path.join(KB, ".ctg-cache", "strictness.json")


def jobs():
    out = []
    for r in json.load(open(CORPUS)):
        y = r["year"]
        if not y or not (2008 <= y <= 2024):
            continue
        try:
            tree = CT.parse(r["criteria"])
        except Exception:
            continue
        for lf in tree["exclusion"].leaves():
            for topic, rx in COMPILED.items():
                if rx.search(lf.text):
                    out.append({"year": y, "topic": topic, "nct": r["nct"], "text": lf.text})
                    break
    return out
