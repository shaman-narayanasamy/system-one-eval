"""Eight systems on identical items: the report of the plan's 2026-10-07 entries.

Per set and system: AUROC with item and cluster bootstrap intervals, accuracy at 0.5, Brier, ECE,
calibration slope. Per open system: AUROC difference to hosted Jev (paired, same resamples),
McNemar exact at 0.5 with Holm within the system and across all 91 comparisons. Repeatability for
every system with two passes. Writes results/report-eight.md, and results/eight.csv and results/repeatability.csv for figures.

    .venv/bin/python compare8.py
"""
import csv
import json
import os

import numpy as np

import datasets
import resample as R
import score as S
from compare import mcnemar_exact

# The 13 core data sets. The paper sets (PubMed post-base `epmc2026`, PubMed human-reviewed `epmc2026_sn`,
# PubMed post-SOM `epmc2026b`) are memorisation controls and are scored by date_subsets.py,
# human_checked_subset.py and paper_set_b.py (plan, 2026-12-10). `epmc2026` used to be the last entry here,
# so the bootstrap stream of the 13 sets, and with it every per-set number, is unchanged.
SETS = ["sara", "contract_nli", "pubmedqa", "injection"] + datasets.SETS2
REPEATED = SETS + ["epmc2026", "epmc2026_sn"]   # every set answered twice in the timed passes (Table 6)
SYS = {"laya": "laya-mlx 0.4B", "gliner_decide": "GLiNER2.5-Decide 340M", "nimble": "Nimble-9B",
       "clef_flash": "Clef-flash 9B", "clef": "Clef 27B", "decider": "Decider 27B", "innerjev": "InnerJev-27B",
       "jev": "Jev (hosted)"}
OPEN = [s for s in SYS if s != "jev"]
SEED, CEIL = 20261007, 0.995
PASS2 = {"laya": "laya-pass2", "nimble": "nimble-pass2"}   # second pass in a sibling folder; others carry epoch 1


def logit(p):
    pc = np.clip(np.asarray(p, float), S.FLOOR, 1 - S.FLOOR)
    return np.log(pc / (1 - pc))


def ci(a):
    return np.percentile(a, [2.5, 97.5])


def main():
    rng = np.random.default_rng(SEED)
    lines, csv_rows = [], []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731
    say("# Eight systems, identical items and frozen questions")
    say()
    say(f"Bootstrap {R.B} resamples, seed {SEED}. Cluster intervals resample whole groups where a set has a "
        "grouping variable (statute, question, description, bank, policy, source report, recall event); the "
        "item interval is shown beside it. † marks AUROC at or above 0.995, where the interval collapses; "
        "the number of wrongly ranked positive-negative pairs is given instead. Hosted Jev: epoch 0.")
    per_set = {}
    for name in SETS:
        D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None} for s in SYS}
        ids = sorted(set.intersection(*(set(d) for d in D.values())))
        y = np.array([D["jev"][i]["gold"] for i in ids]).astype(int)
        P = {s: np.array([D[s][i]["noul"] for i in ids], float) for s in SYS}
        grp = R.groups(name, ids)
        point = {s: R.auroc(P[s], y) for s in SYS}
        boots = {}
        for kind, g in (("item", None), ("cluster", grp)):
            if kind == "cluster" and g is None:
                continue
            out = np.empty((R.B, len(SYS)))
            for b, idx in enumerate(R.indices(len(y), g, R.B, rng)):
                yy = y[idx]
                out[b] = [R.auroc(P[s][idx], yy) for s in SYS]
            boots[kind] = out
        main_kind = "cluster" if "cluster" in boots else "item"
        stats = {}
        for j, s in enumerate(SYS):
            p = P[s]
            correct = ((p > .5).astype(int) == y)
            (_, slope), (_, se) = S.logistic(logit(p)[:, None], y)
            st = {"auroc": point[s], "acc": correct.mean(), "yes": (p > .5).mean(),
                  "brier": float(np.mean((p - y) ** 2)), "ece": S.ece(p, y), "slope": slope, "slope_se": se,
                  "errors": R.ranking_errors(p, y)}
            for kind, out in boots.items():
                st[f"{kind}_ci"] = ci(out[:, j])
                if s != "jev":
                    jj = list(SYS).index("jev")
                    st[f"{kind}_diff_ci"] = ci(out[:, j] - out[:, jj])
                    st[f"{kind}_diff_se"] = float(np.std(out[:, j] - out[:, jj], ddof=1))
            if s != "jev":
                st["diff"] = point[s] - point["jev"]
                cj = ((P["jev"] > .5).astype(int) == y)
                st["mcnemar"] = mcnemar_exact(int((cj & ~correct).sum()), int((correct & ~cj).sum()))
            stats[s] = st
            csv_rows.append({"set": name, "system": s, "n": len(y), "auroc": point[s],
                             "ci_lo": st[f"{main_kind}_ci"][0], "ci_hi": st[f"{main_kind}_ci"][1], "ci_kind": main_kind,
                             "acc": st["acc"], "says_yes": st["yes"], "brier": st["brier"], "ece": st["ece"],
                             "slope": slope, "diff_to_jev": st.get("diff"),
                             "diff_lo": st.get(f"{main_kind}_diff_ci", [None, None])[0],
                             "diff_hi": st.get(f"{main_kind}_diff_ci", [None, None])[1],
                             "mcnemar_p": st.get("mcnemar")})
        per_set[name] = {"n": len(y), "groups": None if grp is None else len(set(grp)), "kind": main_kind,
                         "stats": stats}
        print(f"  {name}: done", flush=True)

    # Holm: within each system across the 13 sets, and across all 91 comparisons
    holm_within, all_p = {}, []
    for s in OPEN:
        ps = np.array([per_set[n]["stats"][s]["mcnemar"] for n in SETS])
        holm_within[s] = dict(zip(SETS, S.holm(ps)))
        all_p += [(s, n, p) for n, p in zip(SETS, ps)]
    adj_all = S.holm(np.array([p for _, _, p in all_p]))
    holm_all = {(s, n): a for (s, n, _), a in zip(all_p, adj_all)}

    say()
    say("## Table 1. AUROC (probability of yes against the gold label; 0.5 = chance)")
    say()
    say("| set | n | unit | " + " | ".join(SYS.values()) + " |")
    say("|---|---|---|" + "---|" * len(SYS))
    for name in SETS:
        d = per_set[name]
        cells = []
        for s in SYS:
            st = d["stats"][s]
            cells.append(f"{st['auroc']:.2f}" + ("†" if st["auroc"] >= CEIL else ""))
        unit = R.UNIT.get(name, "item") + (f" ({d['groups']})" if d["groups"] else "")
        say(f"| {name} | {d['n']} | {unit} | " + " | ".join(cells) + " |")
    say(f"| **mean of {len(SETS)}** | | | " + " | ".join(f"**{np.mean([per_set[n]['stats'][s]['auroc'] for n in SETS]):.3f}**" for s in SYS) + " |")

    say()
    say("## Table 2. AUROC difference to hosted Jev, paired on the same items")
    say()
    say("Cluster bootstrap 95% CI where the set has a unit, item bootstrap otherwise; the item CI in parentheses "
        f"for clustered sets. McNemar exact at the 0.5 threshold; Holm within the system ({len(SETS)} sets) / "
        f"across all {len(SETS) * len(OPEN)}.")
    for s in OPEN:
        say()
        say(f"### {SYS[s]}")
        say()
        say("| set | difference | 95% CI | (item CI) | McNemar p | Holm within / all |")
        say("|---|---|---|---|---|---|")
        for name in SETS:
            st = per_set[name]["stats"][s]
            k = per_set[name]["kind"]
            lo, hi = st[f"{k}_diff_ci"]
            item = f"({st['item_diff_ci'][0]:+.3f}, {st['item_diff_ci'][1]:+.3f})" if k == "cluster" else ""
            say(f"| {name} | {st['diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {item} | {st['mcnemar']:.2g} | "
                f"{holm_within[s][name]:.2g} / {holm_all[(s, name)]:.2g} |")
        within = sum(-0.05 < per_set[n]["stats"][s][f"{per_set[n]['kind']}_diff_ci"][0]
                     and per_set[n]["stats"][s][f"{per_set[n]['kind']}_diff_ci"][1] < 0.05 for n in SETS)
        say()
        say(f"Sets whose 95% CI lies inside the ±0.05 margin: {within} of {len(SETS)}.")

    say()
    say("## Table 3. AUROC 95% intervals per system (cluster where available; item in parentheses)")
    say()
    say("| set | " + " | ".join(SYS.values()) + " |")
    say("|---|" + "---|" * len(SYS))
    for name in SETS:
        d = per_set[name]
        cells = []
        for s in SYS:
            st = d["stats"][s]
            if st["auroc"] >= CEIL:
                w, t, tot = st["errors"]
                cells.append(f"† {w} wrong, {t} tied of {tot:,} pairs")
                continue
            lo, hi = st[f"{d['kind']}_ci"]
            c = f"[{lo:.3f}, {hi:.3f}]"
            if d["kind"] == "cluster":
                c += f" ([{st['item_ci'][0]:.3f}, {st['item_ci'][1]:.3f}])"
            cells.append(c)
        say(f"| {name} | " + " | ".join(cells) + " |")

    say()
    say("## Table 4. Accuracy at the 0.5 threshold, and share of items answered yes")
    say()
    say("| set | gold yes | " + " | ".join(SYS.values()) + " |")
    say("|---|---|" + "---|" * len(SYS))
    for name in SETS:
        d = per_set[name]
        ids_y = np.mean([r["gold"] for r in S.load(name, "jev") if r["gold"] is not None])
        say(f"| {name} | {ids_y:.0%} | " + " | ".join(f"{d['stats'][s]['acc']:.1%} ({d['stats'][s]['yes']:.0%})" for s in SYS) + " |")

    say()
    say("## Table 5. Calibration: slope of the logit (1 = calibrated, <1 overconfident, >1 underconfident), ECE")
    say()
    say("| set | " + " | ".join(SYS.values()) + " |")
    say("|---|" + "---|" * len(SYS))
    for name in SETS:
        d = per_set[name]
        say(f"| {name} | " + " | ".join(f"{d['stats'][s]['slope']:.2f}, {d['stats'][s]['ece']:.3f}" for s in SYS) + " |")
    say()
    say("GLiNER2.5-Decide's probability is a softmax over its two label scores; its model card warns these need "
        "not form a probability distribution, so its calibration carries that caveat.")

    # --- repeatability
    say()
    say("## Table 6. Repeatability: two identical passes")
    say()
    say("| system | paired answers | label flips | flip rate [Wilson 95%] | identical probabilities | max |difference| |")
    say("|---|---|---|---|---|---|")
    rep_rows = []
    for s in SYS:
        pairs = []
        for name in REPEATED:
            f = f"{S.RAW}/{s}/{name}.jsonl"
            if not os.path.exists(f):
                continue
            rows = [json.loads(l) for l in open(f)]
            rows = [r for r in rows if "error" not in r]
            if s in PASS2:
                g = f"{S.RAW}/{PASS2[s]}/{name}.jsonl"
                if not os.path.exists(g):
                    continue
                a = {r["id"]: r["noul"] for r in rows}
                b = {json.loads(l)["id"]: json.loads(l)["noul"] for l in open(g)}
            else:
                a = {r["id"]: r["noul"] for r in rows if r.get("epoch", 0) == 0}
                b = {r["id"]: r["noul"] for r in rows if r.get("epoch", 0) == 1}
            pairs += [(a[i], b[i]) for i in a.keys() & b.keys()]
        if not pairs:
            say(f"| {SYS[s]} | second pass pending | | | | |")
            continue
        A = np.array(pairs)
        flips = int(((A[:, 0] > .5) != (A[:, 1] > .5)).sum())
        lo, hi = S.wilson(flips, len(A))
        rep_rows.append({"system": s, "pairs": len(A), "flips": flips, "rate": flips / len(A), "lo": lo, "hi": hi,
                         "identical": (A[:, 0] == A[:, 1]).mean(), "max_abs_diff": np.abs(A[:, 0] - A[:, 1]).max()})
        say(f"| {SYS[s]} | {len(A):,} | {flips} | {flips/len(A):.2%} [{lo:.2%}, {hi:.2%}] | "
            f"{(A[:, 0] == A[:, 1]).mean():.1%} | {np.abs(A[:, 0] - A[:, 1]).max():.3f} |")
        if len(A) < 29000:
            say(f"| | (partial: second pass not complete) | | | | |")

    for path, rows in (("results/eight.csv", csv_rows), ("results/repeatability.csv", rep_rows)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    open("results/report-eight.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
