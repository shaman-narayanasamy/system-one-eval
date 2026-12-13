"""Contamination probe (AGENTS.md rule 6) for large training-data dumps. Same spans as
probe_contamination.py (an eight-word span from the middle of each item, lower-cased and
whitespace-collapsed), searched in one pass over the data instead of one scan per span.

Match rule: the span equals eight consecutive whole words of a normalised line of the searched
text. This is slightly stricter than probe_contamination.py, which also counts a span whose first or
last word is the end or start of a longer word, and a span that runs across two lines (two fields).

    .venv/bin/python probe_contamination_grep.py SET [SET ...] --search FILE [FILE ...]
"""
import json
import os
import sys

import datasets
import paths
from probe_contamination import norm, span


def main():
    args = sys.argv[1:]
    cut = args.index("--search")
    sets, files = datasets.expand(args[:cut]), args[cut + 1:]
    probes = {n: {iid: span(st) for iid, st, _ in datasets.load(n)} for n in sets}
    spans = {p for P in probes.values() for p in P.values() if p}
    first = {p.split(" ", 1)[0] for p in spans}
    found = set()
    for f in files:
        with open(f, errors="replace") as src:
            for line in src:
                w = norm(line).split(" ")
                for i in range(len(w) - 7):
                    if w[i] in first:
                        s = " ".join(w[i:i + 8])
                        if s in spans:
                            found.add(s)
        print(f"searched {f}: {len(found)} distinct spans found so far", file=sys.stderr, flush=True)
    report = {"files": files, "method": "whole-word 8-gram match, line-normalised", "sets": {}}
    for n, P in probes.items():
        hits = sorted(i for i, p in P.items() if p and p in found)
        report["sets"][n] = {"items": len(P), "probed": sum(p is not None for p in P.values()), "hits": hits}
        print(f"{n:20s} probed {report['sets'][n]['probed']:6d} of {len(P):6d}  hits {len(hits)}")
    report["probes"] = probes
    out = os.path.join(paths.ROOT, "results", f"probes-grep-{'-'.join(args[:cut])}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(report, open(out, "w"))
    print(out)


if __name__ == "__main__":
    main()
