"""Accuracy among the most confident items, per set and system (plan, 2026-10-13; checklist item C2).

Confidence = max(p, 1 - p), first pass. Bands: the 10%, 25% and 50% most confident scored items and
all items; ties at the band edge are kept. Descriptive, post hoc. Writes results/confidence-bands.csv.

    .venv/bin/python confidence_bands.py
"""
import csv

import numpy as np

import score as S
from compare8 import SETS, SYS

BANDS = [0.10, 0.25, 0.50, 1.00]


def main():
    rows = []
    for name in SETS:
        for s in SYS:
            R = [r for r in S.load(name, s) if r["gold"] is not None]
            p = np.array([r["noul"] for r in R], float)
            y = np.array([r["gold"] for r in R]).astype(int)
            conf, hit = np.maximum(p, 1 - p), (p > .5).astype(int) == y
            order = np.sort(conf)[::-1]
            for b in BANDS:
                edge = order[max(1, int(round(b * len(conf)))) - 1]
                m = conf >= edge
                rows.append({"set": name, "system": s, "band": b, "n": int(m.sum()), "n_all": len(conf),
                             "min_confidence": float(edge), "accuracy": float(hit[m].mean())})
    with open("results/confidence-bands.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # summary: mean over the 13 core sets of accuracy in each band
    for s in SYS:
        print(f"{SYS[s]:24s}", "  ".join(f"top {int(b * 100):3d}%: {np.mean([r['accuracy'] for r in rows if r['system'] == s and r['band'] == b]):.1%}" for b in BANDS))
    worst = sorted((r for r in rows if r["band"] == 0.10 and r["system"] in ("jev", "decider", "innerjev", "clef", "clef_flash", "nimble")), key=lambda r: r["accuracy"])[:6]
    print("lowest top-10% accuracy, models of 9B or more:", [(r["set"], r["system"], round(r["accuracy"], 3), r["n"]) for r in worst])


if __name__ == "__main__":
    main()
