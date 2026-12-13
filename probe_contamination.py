"""Contamination probe (AGENTS.md rule 6): search item text in a system's published training data.

One eight-word span per item, taken from the middle of its state text, lower-cased with
whitespace collapsed. A hit is a span found verbatim in any searched file. Absence of hits says
nothing about base-model pre-training data, which is not inspectable.

    .venv/bin/python probe_contamination.py SET [SET ...] --search FILE [FILE ...]

`v2` expands to every version-2 set. Prints counts per set and writes the probes and hits to
<data root>/results/probes-<sets>.json.
"""
import json
import os
import re
import sys

import datasets
import paths


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def span(state, k=8):
    words = norm(" ".join(str(v) for v in state.values())).split(" ")
    if len(words) < k:
        return None
    i = (len(words) - k) // 2
    return " ".join(words[i:i + k])


def main():
    args = sys.argv[1:]
    cut = args.index("--search")
    sets, files = datasets.expand(args[:cut]), args[cut + 1:]
    probes = {n: {iid: span(st) for iid, st, _ in datasets.load(n)} for n in sets}
    hay = [norm(open(f, errors="replace").read()) for f in files]
    report = {"files": files, "sets": {}}
    for n, P in probes.items():
        hits = sorted(i for i, p in P.items() if p and any(p in h for h in hay))
        report["sets"][n] = {"items": len(P), "probed": sum(p is not None for p in P.values()), "hits": hits}
        print(f"{n:20s} probed {report['sets'][n]['probed']:6d} of {len(P):6d}  hits {len(hits)}")
    report["probes"] = probes
    out = os.path.join(paths.ROOT, "results", f"probes-{'-'.join(args[:cut])}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(report, open(out, "w"))
    print(out)


if __name__ == "__main__":
    main()
