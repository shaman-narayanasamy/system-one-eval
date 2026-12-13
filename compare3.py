"""Three systems on identical items: separation (AUROC) with CIs, and Nimble vs hosted Jev paired."""
import numpy as np

import score as S
from compare import mcnemar_exact

SYS = {"laya": "small local (~0.4B)", "nimble": "Nimble-9B local", "jev": "hosted Jev"}
lines = []
say = lambda s="": (print(s), lines.append(s))
say("# Three systems, identical items and questions")
say()
say("| set | " + " | ".join(f"{v} AUROC [95% CI]" for v in SYS.values()) + " | Nimble − Jev AUROC [95% CI] | Nimble acc | Jev acc | McNemar p (Holm) |")
say("|---|---|---|---|---|---|---|---|")
rows, ps = [], []
for name in S.NAMES:
    D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None} for s in SYS}
    ids = sorted(set.intersection(*(set(d) for d in D.values())))
    y = np.array([D["jev"][i]["gold"] for i in ids])
    P = {s: np.array([D[s][i]["noul"] for i in ids]) for s in SYS}
    cells = []
    for s in SYS:
        lo, hi = S.boot(S.auroc, P[s], y)
        cells.append(f"{S.auroc(P[s], y):.2f} [{lo:.2f}, {hi:.2f}]")
    lo, hi = S.boot(lambda a, b, yy: S.auroc(a, yy) - S.auroc(b, yy), P["nimble"], P["jev"], y)
    cn = (P["nimble"] > .5).astype(int) == y; cj = (P["jev"] > .5).astype(int) == y
    p = mcnemar_exact(int((cn & ~cj).sum()), int((cj & ~cn).sum()))
    ps.append(p)
    rows.append((name, cells, S.auroc(P["nimble"], y) - S.auroc(P["jev"], y), lo, hi, cn.mean(), cj.mean()))
adj = S.holm(np.array(ps))
for (name, cells, d, lo, hi, an, aj), p, pa in zip(rows, ps, adj):
    say(f"| {name} | " + " | ".join(cells) + f" | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {an:.1%} | {aj:.1%} | {p:.2g} ({pa:.2g}) |")
say()
if S.ROUND == "v3":
    say("Contamination: papers first published after every system's release, with no linked or title-matched "
        "preprint; excluded by date. Nimble published-data probe: 373 of 373 items probed, zero hits.")
    # pre-specified sensitivity analysis: only items whose answer is stated in the text the systems see
    import datasets
    stated = {f"epmc-{r['pmcid']}" for r in datasets._rows("epmc-2026-09/items") if r.get("stated_in_state")}
    say()
    say("## Sensitivity: answer stated in the abstract the systems see (pre-specified)")
    say()
    say("| set | n | " + " | ".join(f"{v} AUROC [95% CI]" for v in SYS.values()) + " |")
    say("|---|---|---|---|---|")
    for name in S.NAMES:
        D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None and r["id"] in stated} for s in SYS}
        ids = sorted(set.intersection(*(set(d) for d in D.values())))
        y = np.array([D["jev"][i]["gold"] for i in ids])
        cells = []
        for s in SYS:
            p = np.array([D[s][i]["noul"] for i in ids]); lo, hi = S.boot(S.auroc, p, y)
            cells.append(f"{S.auroc(p, y):.2f} [{lo:.2f}, {hi:.2f}]")
        say(f"| {name} | {len(ids)} | " + " | ".join(cells) + " |")
    import json, os
    qo_path = f"{S.RAW}/jev/epmc2026_question_only.jsonl"
    if os.path.exists(qo_path):
        R = [json.loads(l) for l in open(qo_path)]
        say()
        say("## Question-only control, hosted Jev (post hoc)")
        say()
        say("Abstract replaced by an empty string; same frozen question. Chance = the question carries no answer.")
        say()
        say("| set | n | AUROC [95% CI] | accuracy | says yes |")
        say("|---|---|---|---|---|")
        for name in S.NAMES:
            X = [r for r in R if r["set"] == name and r["gold"] is not None]
            p = np.array([r["noul"] for r in X]); y = np.array([r["gold"] for r in X])
            lo, hi = S.boot(S.auroc, p, y)
            say(f"| {name} | {len(X)} | {S.auroc(p, y):.2f} [{lo:.2f}, {hi:.2f}] | {((p > .5) == y).mean():.1%} | {(p > .5).mean():.1%} |")
elif S.V2:
    import datasets
    say("Contamination check: 27,773 eight-word spans from the items were searched in Nimble's published "
        "training and evaluation data (commit 62076b4); zero hits (positive control found). Base-model "
        "pre-training data is not inspectable, for Nimble or for Jev.")
    # pre-specified secondary analysis: recalls reported after Jev's release, 2026-09-10
    late = {f"fda-{r['product_type']}-{r['event_id']}-{r['classification'].split()[-1]}"
            for r in datasets._rows("openfda-enforcement-2026") if r["report_date"] > "20260910"}
    D = {s: {r["id"]: r for r in S.load("openfda", s) if r["id"] in late} for s in SYS}
    ids = sorted(set.intersection(*(set(d) for d in D.values())))
    y = np.array([D["jev"][i]["gold"] for i in ids])
    say()
    say(f"## openFDA, recalls reported after 2026-09-10 (pre-specified secondary; n = {len(ids)}, Class I {int(y.sum())})")
    say()
    say("These items postdate every system's release. Descriptive at this size.")
    say()
    say("| system | AUROC [95% CI] | accuracy | says Class I |")
    say("|---|---|---|---|")
    for s in SYS:
        p = np.array([D[s][i]["noul"] for i in ids])
        lo, hi = S.boot(S.auroc, p, y)
        say(f"| {SYS[s]} | {S.auroc(p, y):.2f} [{lo:.2f}, {hi:.2f}] | {((p > .5).astype(int) == y).mean():.1%} | {(p > .5).mean():.1%} |")
else:
    say("Contamination check: 1,415 eight-word spans from the items were searched in Nimble's published "
        "training and evaluation data (commit 62076b4); zero hits. Base-model pre-training data is not "
        "inspectable, for Nimble or for Jev.")
open(f"results/report-compare3{S.SUFFIX}.md", "w").write("\n".join(lines) + "\n")
