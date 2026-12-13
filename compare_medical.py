"""Medical SOMs on the biomedical sets: post hoc, reported separately (plan entries 2026-10-22).

Per set and system: AUROC with cluster (or item) bootstrap interval, the paired AUROC difference to
hosted Jev on the same items, accuracy at 0.5, ECE, and label flips between the two passes.
Decider 27B is shown as the best open v1 system for reference. BioDecision's pubmedqa and phee
items are largely in its training data (probe, 2026-10-22), so those cells are marked and not
compared. Never pooled with the eight v1 systems. Writes results/report-medical.md.

    .venv/bin/python compare_medical.py
"""
import json

import numpy as np

import resample as R
import score as S

SETS = ["pubmedqa", "epmc2026", "epmc2026_sn", "epmc2026b", "phee"]
SYS = {"jev": "Jev (hosted)", "decider": "Decider 27B (v1 ref.)", "meddecider_4b": "MedDecider-4B",
       "meddecider_9b": "MedDecider-9B", "meddecider_27b": "MedDecider-27B", "meddecider_31b": "MedDecider-31B",
       "biodecision_4b": "BioDecision-4B"}
CONTAMINATED = {("biodecision_4b", "pubmedqa"), ("biodecision_4b", "phee")}
SEED = 20261022


def flips(name, s):
    rows = [json.loads(l) for l in open(f"{S.RAW}/{s}/{name}.jsonl")]
    by = {}
    for r in rows:
        if "error" not in r:
            by.setdefault(r["id"], {})[r.get("epoch", 0)] = r["noul"]
    pairs = [(v[0], v[1]) for v in by.values() if 0 in v and 1 in v]
    return sum((a > .5) != (b > .5) for a, b in pairs), len(pairs)


def main():
    rng = np.random.default_rng(SEED)
    out = ["# Medical SOMs on the biomedical sets (post hoc, separate from v1)", "",
           f"Bootstrap {R.B} resamples, seed {SEED}; cluster intervals where the set has a unit. "
           "Difference = system AUROC minus Jev AUROC on the same items and resamples. "
           "* = items largely in the system's published training data (not compared).", ""]
    for name in SETS:
        D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None} for s in SYS}
        ids = sorted(set.intersection(*(set(d) for d in D.values())))
        y = np.array([D["jev"][i]["gold"] for i in ids]).astype(int)
        P = {s: np.array([D[s][i]["noul"] for i in ids], float) for s in SYS}
        g = R.groups(name, ids)
        boots = np.array([[R.auroc(P[s][idx], y[idx]) for s in SYS] for idx in R.indices(len(y), g, R.B, rng)])
        jj = list(SYS).index("jev")
        out += [f"## {name} (n = {len(y)}, {'cluster' if g is not None else 'item'} bootstrap)", "",
                "| system | AUROC [95% CI] | diff to Jev [95% CI] | acc at 0.5 | ECE | flips between passes |",
                "|---|---|---|---|---|---|"]
        for j, s in enumerate(SYS):
            p = P[s]; a = R.auroc(p, y); lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            mark = "*" if (s, name) in CONTAMINATED else ""
            if s == "jev" or mark:
                diff = "–"
            else:
                d = boots[:, j] - boots[:, jj]; dl, dh = np.percentile(d, [2.5, 97.5])
                diff = f"{a - R.auroc(P['jev'], y):+.3f} [{dl:+.3f}, {dh:+.3f}]"
            f, n = flips(name, s)
            out.append(f"| {SYS[s]}{mark} | {a:.3f} [{lo:.3f}, {hi:.3f}] | {diff} | "
                       f"{((p > .5).astype(int) == y).mean():.3f} | {S.ece(p, y):.3f} | {f} of {n} |")
        out.append("")
        print(f"{name}: done", flush=True)
    open("results/report-medical.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
