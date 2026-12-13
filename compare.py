"""Hosted vs local on identical items (plan: McNemar exact, bootstrap CI on the difference),
plus hosted repeatability (two identical passes). Appends to results/report-compare.md.
"""
import json
import math

import numpy as np

import score as S
from paths import RAW


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)



def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say("# Hosted Jev vs local open model, identical items")
    say()
    say("| set | n | local acc | hosted acc | only hosted right | only local right | McNemar p | Holm p | "
        "AUROC local | AUROC hosted | AUROC diff [95% CI] |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    ps, rows_out = [], []
    for name in S.NAMES:
        L = {r["id"]: r for r in S.load(name, "laya") if r["gold"] is not None}
        H = {r["id"]: r for r in S.load(name, "jev") if r["gold"] is not None}
        ids = sorted(set(L) & set(H))
        y = np.array([L[i]["gold"] for i in ids])
        pl = np.array([L[i]["noul"] for i in ids]); ph = np.array([H[i]["noul"] for i in ids])
        cl = ((pl > .5).astype(int) == y); ch = ((ph > .5).astype(int) == y)
        b, c = int((ch & ~cl).sum()), int((cl & ~ch).sum())
        p = mcnemar_exact(b, c)
        al, ah = S.auroc(pl, y), S.auroc(ph, y)
        lo, hi = S.boot(lambda a, bb, yy: S.auroc(bb, yy) - S.auroc(a, yy), pl, ph, y)
        ps.append(p)
        rows_out.append((name, len(ids), cl.mean(), ch.mean(), b, c, p, al, ah, ah - al, lo, hi))
    adj = S.holm(np.array(ps))
    for (name, n, al_, ah_, b, c, p, al, ah, d, lo, hi), pa in zip(rows_out, adj):
        say(f"| {name} | {n} | {al_:.1%} | {ah_:.1%} | {b} | {c} | {p:.2g} | {pa:.2g} | "
            f"{al:.2f} | {ah:.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")

    say()
    say("## Hosted repeatability (two identical requests)")
    say()
    say("| set | pairs | label flips at 0.5 [95% CI] | mean abs difference in Noul | max abs difference |")
    say("|---|---|---|---|---|")
    for name in S.NAMES:
        R = [json.loads(l) for l in open(f"{RAW}/jev/{name}.jsonl") if "error" not in l]
        e = {0: {}, 1: {}}
        for r in R:
            e[r["epoch"]][r["id"]] = r["noul"]
        ids = sorted(set(e[0]) & set(e[1]))
        a = np.array([e[0][i] for i in ids]); b = np.array([e[1][i] for i in ids])
        flips = int(((a > .5) != (b > .5)).sum())
        lo, hi = S.wilson(flips, len(ids))
        say(f"| {name} | {len(ids)} | {flips} ({flips/len(ids):.1%}) [{lo:.1%}, {hi:.1%}] | "
            f"{np.abs(a-b).mean():.4f} | {np.abs(a-b).max():.2f} |")

    say()
    say("## Threshold (post hoc, exploratory)")
    say()
    say("Hosted Noul values are shifted low on some sets (it says yes less often than the truth). "
        "Accuracy at the best single threshold, chosen on the same items, is an optimistic upper bound "
        "and is not a result; it shows how much of the error is placement of the cut, not ranking.")
    say()
    say("| set | acc at 0.5 | best threshold | acc at best (optimistic) |")
    say("|---|---|---|---|")
    for name in S.NAMES:
        H = [r for r in S.load(name, "jev") if r["gold"] is not None]
        p = np.array([r["noul"] for r in H]); y = np.array([r["gold"] for r in H])
        grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
        accs = [((p > t).astype(int) == y).mean() for t in grid]
        t = grid[int(np.argmax(accs))]
        say(f"| {name} | {((p > .5).astype(int) == y).mean():.1%} | {t:.2f} | {max(accs):.1%} |")

    open(f"results/report-compare{S.SUFFIX}.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
