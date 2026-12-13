"""Top-up draw for the `sn_fields` check (plan entry 2026-10-12): papers from the September fetch
that were eligible, in SN's fields and not drawn on 2026-09-30, in a fresh seeded order. Items are
written for papers in this order until 8 usable items exist; skips are logged with their reason.
Writes <data>/epmc-2026-09/topup-order.jsonl (the full ordered pool) and prints the first papers.

    .venv/bin/python topup_epmc.py [N_PRINT]
"""
import json
import os
import random
import sys

import fetch_epmc as F
from paths import DATA

SEED, TARGET = 20261012, 8
D = os.path.join(DATA, "epmc-2026-09")
rows = [json.loads(l) for l in open(f"{D}/candidates.jsonl")]
drawn = {json.loads(l)["pmcid"] for l in open(f"{D}/selected.jsonl")}
excluded = {h["pmcid"] for h in json.load(open(f"{D}/preprint_title_hits.json"))}
pool = [r for r in sorted(rows, key=lambda r: r["pmcid"])
        if F.split(r["abstract"]) and r["pmcid"] not in drawn and r["pmcid"] not in excluded
        and F.SN_FIELDS.search(" ".join([r["title"] or ""] + r["keywords"] + r["mesh"]))]
order = random.Random(SEED).sample(pool, len(pool))
with open(f"{D}/topup-order.jsonl", "w") as f:
    for i, r in enumerate(order, 1):
        state, conclusion = F.split(r["abstract"])
        f.write(json.dumps({**r, "topup_rank": i, "stratum": "sn_fields", "abstract_without_conclusion": state,
                            "conclusion": conclusion}) + "\n")
json.dump({"seed": SEED, "target_usable_items": TARGET, "pool": len(pool), "source": "candidates.jsonl of 2026-09-30",
           "rule": "take papers in this order until 8 usable items; log every skip"}, open(f"{D}/MANIFEST-topup.json", "w"), indent=1)
print(f"pool {len(pool)} papers in SN fields, not drawn before; seed {SEED}; order written")
for r in order[:int(sys.argv[1]) if len(sys.argv) > 1 else 10]:
    state, conclusion = F.split(r["abstract"])
    print(f"\n=== rank {order.index(r)+1}. {r['title']}  ({r['journal']}, {r['pmcid']}, {r['first_pdate']})\n{state}\n\nCONCLUSION: {conclusion}")
