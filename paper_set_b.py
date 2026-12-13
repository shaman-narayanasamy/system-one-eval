"""Second post-release paper set, `epmc2026b` (plan, 2026-10-13): papers first published after the
release of all eight systems. Reported on its own; it does not enter the analyses of the 13 core sets.

Per system: AUROC with a 95% percentile interval (10,000 item resamples), wrongly ranked pairs,
accuracy at 0.5 with a Wilson interval, share answered yes, and label flips between the two
passes. The September paper set and PubMedQA are shown beside it from results/eight.csv.
Writes results/epmc2026b.csv and results/report-epmc2026b.md.

    .venv/bin/python paper_set_b.py
"""
import csv
import json
import os

import numpy as np

import datasets
import resample as R
import score as S
from compare8 import SYS, SEED, CEIL, PASS2

NAME = "epmc2026b"


def second_pass(system):
    if system in PASS2:
        return {json.loads(l)["id"]: json.loads(l)["noul"] for l in open(f"{S.RAW}/{PASS2[system]}/{NAME}.jsonl")}
    rows = [json.loads(l) for l in open(f"{S.RAW}/{system}/{NAME}.jsonl")]
    return {r["id"]: r["noul"] for r in rows if "error" not in r and r.get("epoch", 0) == 1}


def main():
    rng = np.random.default_rng(SEED)
    items = {i: g for i, _, g in datasets.load(NAME)}
    D = {s: {r["id"]: r for r in S.load(NAME, s)} for s in SYS}
    for s in SYS:                                  # coverage: every loader item answered once per pass, no extras
        assert set(D[s]) == set(items), (s, len(D[s]), len(items))
        assert set(second_pass(s)) == set(items), (s, "second pass")
    ids = sorted(i for i, g in items.items() if g is not None)
    y = np.array([items[i] for i in ids]).astype(int)
    P = {s: np.array([D[s][i]["noul"] for i in ids], float) for s in SYS}
    boots = np.array([[R.auroc(P[s][idx], y[idx]) for s in SYS] for idx in R.indices(len(y), None, R.B, rng)])
    old = {(r["set"], r["system"]): float(r["auroc"]) for r in csv.DictReader(open("results/eight.csv"))}
    rows, lines = [], []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731
    say("# Second post-release paper set (`epmc2026b`)")
    say()
    say(f"Papers first published 2026-10-06 to 2026-10-10, after the release of all eight systems (last: 2026-10-05). "
        f"{len(items)} items answered, {len(y)} scored ({int(y.sum())} yes, {len(y) - int(y.sum())} no); "
        f"{len(items) - len(y)} `maybe`. 95% percentile intervals from {R.B} item resamples, seed {SEED}. "
        f"† = AUROC at or above {CEIL}.")
    say()
    say("| system | AUROC [95% CI] | wrongly ranked pairs | accuracy at 0.5 [Wilson 95%] | answers yes | labels flipped between passes | "
        "AUROC, September papers | AUROC, PubMedQA |")
    say("|---|---|---|---|---|---|---|---|")
    for j, s in enumerate(SYS):
        p = P[s]
        a = R.auroc(p, y)
        lo, hi = np.nanpercentile(boots[:, j], [2.5, 97.5])
        wrong, tied, pairs = R.ranking_errors(p, y)
        k = int(((p > .5).astype(int) == y).sum())
        alo, ahi = S.wilson(k, len(y))
        b = second_pass(s)
        allp = np.array([[D[s][i]["noul"], b[i]] for i in sorted(items)])
        flips = int(((allp[:, 0] > .5) != (allp[:, 1] > .5)).sum())
        rows.append({"system": s, "n": len(y), "yes": int(y.sum()), "auroc": a, "ci_lo": lo, "ci_hi": hi,
                     "wrong_pairs": wrong, "tied_pairs": tied, "pairs": pairs, "acc": k / len(y), "acc_lo": alo,
                     "acc_hi": ahi, "says_yes": float((p > .5).mean()), "flips": flips, "answered": len(items),
                     "auroc_epmc2026": old[("epmc2026", s)], "auroc_pubmedqa": old[("pubmedqa", s)]})
        say(f"| {SYS[s]} | {a:.3f} [{lo:.3f}, {hi:.3f}]{' †' if a >= CEIL else ''} | {wrong} of {pairs:,}"
            f"{f' ({tied} tied)' if tied else ''} | {k / len(y):.1%} [{alo:.1%}, {ahi:.1%}] | {(p > .5).mean():.0%} | "
            f"{flips} of {len(items)} | {old[('epmc2026', s)]:.3f} | {old[('pubmedqa', s)]:.3f} |")
    say()
    say(f"Share of yes keys: {y.mean():.1%} (always-yes accuracy).")
    with open("results/epmc2026b.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    open("results/report-epmc2026b.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
