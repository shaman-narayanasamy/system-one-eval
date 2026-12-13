"""AUROC on the papers whose answer key SN checked by hand, for all eight systems (post hoc, 2026-11-16).

The key of `epmc2026` was written by a language model. SN checked it blind on a sample of papers from his
own fields (<data root>/results/annotations/epmc-check-*.jsonl, 2026-10-08 to 10-12; fact sheet J26). Every
disagreement was adjudicated for the key and one item was dropped as ambiguous, so on the checked papers
the key is human-confirmed. They form the `sn_fields` stratum, loaded as `epmc2026_sn`. This script scores the systems on exactly those papers, all of them and the
ones first published after Jev's release (2026-09-16 or later), with the method of date_subsets.py
(same AUROC, bootstrap and seed). Post hoc. Writes results/human-checked-subset.csv and
results/report-human-checked-subset.md.

    .venv/bin/python human_checked_subset.py
"""
import csv
import json
import os

import numpy as np

import datasets
import resample as R
import score as S
from compare8 import SYS, SEED, CEIL
from paths import ANN


def checked_pmcids():
    """Papers SN marked (main sheet, top-up, second presentations), minus those ruled ambiguous."""
    marked = {}
    for f in ("epmc-check-marks.jsonl", "epmc-check-marks-topup.jsonl", "epmc-check-marks-second.jsonl"):
        for line in open(os.path.join(ANN, f)):
            r = json.loads(line)
            if r.get("mark") is not None:
                marked[r["pmcid"]] = r["mark"]
    dropped = {json.loads(l)["pmcid"] for l in open(os.path.join(ANN, "epmc-check-rulings.jsonl"))
               if json.loads(l)["ruling"].startswith("ambiguous")}
    return {p for p in marked if p not in dropped}


def main():
    rng = np.random.default_rng(SEED)
    pm = checked_pmcids()
    when = {f"epmc-{r['pmcid']}": r["first_pdate"]
            for f in ("epmc-2026-09/items", "epmc-2026-09/items-topup") for r in datasets._rows(f)}
    rows, lines = [], []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731
    say("# AUROC on the hand-checked papers, eight systems (post hoc)")
    say()
    say(f"Papers SN checked blind: {len(pm)} after dropping those ruled ambiguous. Scored items are those with a "
        f"yes or no key. 95% percentile intervals from {R.B} item resamples, seed {SEED}. † = at or above {CEIL}; "
        "wrongly ranked positive-negative pairs in parentheses.")
    say()
    say("| subset | n (yes / no) | " + " | ".join(SYS.values()) + " |")
    say("|---|---|" + "---|" * len(SYS))
    D = {s: {r["id"]: r for r in S.load("epmc2026_sn", s) if r["gold"] is not None} for s in SYS}
    common = set.intersection(*(set(d) for d in D.values()))
    for label, cut in (("hand-checked papers, all", None),
                       ("hand-checked papers, first published 2026-09-16 or later (after Jev's release)", "2026-09-16")):
        ids = sorted(i for i in common if i.removeprefix("epmc-") in pm and (cut is None or when[i] >= cut))
        y = np.array([D["jev"][i]["gold"] for i in ids]).astype(int)
        P = {s: np.array([D[s][i]["noul"] for i in ids], float) for s in SYS}
        boots = np.array([[R.auroc(P[s][idx], y[idx]) for s in SYS] for idx in R.indices(len(y), None, R.B, rng)])
        cells = []
        for j, s in enumerate(SYS):
            a = R.auroc(P[s], y)
            lo, hi = np.nanpercentile(boots[:, j], [2.5, 97.5])
            wrong, tied, pairs = R.ranking_errors(P[s], y)
            rows.append({"subset": label, "n": len(y), "yes": int(y.sum()), "system": s, "auroc": a,
                         "ci_lo": lo, "ci_hi": hi, "wrong_pairs": wrong, "tied_pairs": tied, "pairs": pairs})
            cells.append(f"{a:.2f} [{lo:.2f}, {hi:.2f}]" + (f" † ({wrong} of {pairs:,})" if a >= CEIL else ""))
        say(f"| {label} | {len(y)} ({int(y.sum())} / {len(y) - int(y.sum())}) | " + " | ".join(cells) + " |")
    with open("results/human-checked-subset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    open("results/report-human-checked-subset.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
