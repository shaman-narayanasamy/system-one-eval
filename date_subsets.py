"""AUROC on items by date, for all eight systems (plan, 2026-10-07 correction and 2026-10-13).

Papers of `epmc2026` by first publication date and openFDA recalls by report date, each beside
the full set. An item is post-release only for a system released before it: hosted Jev
(2026-09-15) and laya-mlx (2026-09-19) here; for the other systems these items postdate the base
model only. Post hoc. Writes results/date-subsets.csv and results/report-date-subsets.md.

    .venv/bin/python date_subsets.py
"""
import csv

import numpy as np

import datasets
import resample as R
import score as S
from compare8 import SYS, SEED, CEIL

SUBSETS = [   # (set, label, keep(id) -> bool is built below from these cut-offs)
    ("epmc2026", "all papers", None),
    ("epmc2026", "first published 2026-09-16 or later (after Jev's release)", "2026-09-16"),
    ("epmc2026", "first published 2026-09-20 or later (after laya-mlx's release)", "2026-09-20"),
    ("openfda", "all recalls", None),
    ("openfda", "reported after 2026-09-10 (all after Jev's release)", "20260910"),
]


def dates(name):
    if name == "epmc2026":
        return {f"epmc-{r['pmcid']}": r["first_pdate"] for r in datasets._rows("epmc-2026-09/items")}
    return {f"fda-{r['product_type']}-{r['event_id']}-{r['classification'].split()[-1]}": r["report_date"]
            for r in datasets._rows("openfda-enforcement-2026")}


def main():
    rng = np.random.default_rng(SEED)
    rows, lines = [], []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731
    say("# AUROC by item date, eight systems (post hoc)")
    say()
    say(f"95% percentile intervals from {R.B} item resamples, seed {SEED}. † = at or above {CEIL}; wrongly ranked "
        "positive-negative pairs in parentheses. An item is post-release only for a system released before it "
        "(Jev 2026-09-15, laya-mlx 2026-09-19); for the other systems these items postdate the base model only.")
    say()
    say("| set | subset | n (yes / no) | " + " | ".join(SYS.values()) + " |")
    say("|---|---|---|" + "---|" * len(SYS))
    for name, label, cut in SUBSETS:
        when = dates(name)
        D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None} for s in SYS}
        ids = sorted(i for i in set.intersection(*(set(d) for d in D.values()))
                     if cut is None or (when[i] >= cut if name == "epmc2026" else when[i] > cut))
        y = np.array([D["jev"][i]["gold"] for i in ids]).astype(int)
        P = {s: np.array([D[s][i]["noul"] for i in ids], float) for s in SYS}
        boots = np.array([[R.auroc(P[s][idx], y[idx]) for s in SYS] for idx in R.indices(len(y), None, R.B, rng)])
        cells = []
        for j, s in enumerate(SYS):
            a = R.auroc(P[s], y)
            lo, hi = np.nanpercentile(boots[:, j], [2.5, 97.5])
            wrong, tied, pairs = R.ranking_errors(P[s], y)
            rows.append({"set": name, "subset": label, "n": len(y), "yes": int(y.sum()), "system": s, "auroc": a,
                         "ci_lo": lo, "ci_hi": hi, "wrong_pairs": wrong, "tied_pairs": tied, "pairs": pairs})
            cells.append(f"{a:.2f} [{lo:.2f}, {hi:.2f}]" + (f" † ({wrong} of {pairs:,})" if a >= CEIL else ""))
        say(f"| {name} | {label} | {len(y)} ({int(y.sum())} / {len(y) - int(y.sum())}) | " + " | ".join(cells) + " |")
    with open("results/date-subsets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    open("results/report-date-subsets.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
