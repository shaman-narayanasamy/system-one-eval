"""Wholly-excluded vs conditional share by topic, pre-2017 vs post-2018, for any label source.

Denominator: trials that address the topic in that year (at least one exclusion criterion
matched to the topic). Yearly shares averaged over 2008-2016 and over 2019-2024, as in the
2026-09-21 analysis. The same code runs on both label sets.
"""
import collections
import json
import statistics
import sys

import strictness_jobs as S
from paths import RAW

TOPICS = ["hepatitis B/C", "HIV", "brain metastases", "prior malignancy"]


def rows(source):
    if source == "local":
        return [{"year": r["year"], "topic": r["topic"], "nct": r["nct"], "label": r["label"]}
                for r in json.load(open(S.ORIGINAL))]
    R = [json.loads(l) for l in open(f"{RAW}/jev/strictness.jsonl")]
    return [r for r in R if "label" in r]


def table(source):
    R = rows(source)
    addr = collections.defaultdict(lambda: collections.defaultdict(set))
    lab = {k: collections.defaultdict(lambda: collections.defaultdict(set))
           for k in ("wholly excluded", "conditional")}
    for r in R:
        addr[r["topic"]][r["year"]].add(r["nct"])
        if r["label"] in lab:
            lab[r["label"]][r["topic"]][r["year"]].add(r["nct"])

    def mean(kind, topic, lo, hi):
        v = [100 * len(lab[kind][topic][y]) / len(addr[topic][y])
             for y in range(lo, hi + 1) if addr[topic][y]]
        return statistics.mean(v) if v else float("nan")

    out = {}
    for t in TOPICS:
        out[t] = [mean("wholly excluded", t, 2008, 2016), mean("wholly excluded", t, 2019, 2024),
                  mean("conditional", t, 2008, 2016), mean("conditional", t, 2019, 2024)]
    return out, len(R)


if __name__ == "__main__":
    for source in sys.argv[1:] or ["local", "hosted"]:
        out, n = table(source)
        print(f"\n{source} labels (n={n})")
        print(f"| topic | wholly pre | wholly post | conditional pre | conditional post |")
        print("|---|---|---|---|---|")
        for t, (wp, wq, cp, cq) in out.items():
            print(f"| {t} | {wp:.1f}% | {wq:.1f}% | {cp:.1f}% | {cq:.1f}% |")
