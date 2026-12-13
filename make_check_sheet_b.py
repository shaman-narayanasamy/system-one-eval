"""Blinded answer-key check sheet for the second paper set (`epmc2026b`); plan entry 2026-10-22.

Writes the sheet (no key) and, separately, the key in sheet order. Same format as the 2026-09-30
check of `epmc2026_sn`. Seeded order, so it can be rebuilt exactly.

    .venv/bin/python make_check_sheet_b.py ~/Desktop/epmc2026b-check-sheet.txt
"""
import json
import os
import random
import sys
import textwrap

import paths

SEED = 20261022
src = os.path.join(paths.DATA, "epmc-2026-10-r2", "items.jsonl")
items = [r for r in map(json.loads, open(src)) if r.get("answer") in ("yes", "no", "maybe")]
random.Random(SEED).shuffle(items)
out = sys.argv[1]
with open(out, "w") as f:
    f.write("Answer-key check: second post-release paper set (epmc2026b)\n"
            "For each item: read the abstract (conclusion included) and answer the question the way the "
            "authors' conclusion answers it.\nWrite yes, no or maybe after 'you:'. Leave blank to skip. "
            "The key is not on this sheet.\n\n")
    for n, r in enumerate(items, 1):
        body = textwrap.fill(r["abstract_without_conclusion"], 100)
        f.write(f"=== {n}. {r['title']}  ({r['journal']}, {r['pmcid']})\n\n{body}\n\n"
                f"CONCLUSION: {r['conclusion']}\n\nQUESTION: {r['question']}\nyou: \n\n")
key = [{"n": n, "pmcid": r["pmcid"], "answer": r["answer"]} for n, r in enumerate(items, 1)]
kp = os.path.join(paths.DATA, "epmc-2026-10-r2", "check-sheet-key.json")
json.dump({"seed": SEED, "source": src, "items": key}, open(kp, "w"), indent=1)
print(len(items), "items ->", out, "| key ->", kp)
