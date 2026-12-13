"""Review dashboard: one self-contained HTML page over the raw outputs of all three systems.

Benchmarks: every item with its text, gold label and each system's probability.
Eligibility: aggregates only (label mix, agreement, trend). Per-criterion labels stay hidden
so the 74-item sheet can be marked blind.

    .venv/bin/python dashboard.py        # writes <data root>/dashboard/index.html
"""
import collections
import datetime
import json
import os

import numpy as np

import datasets
import paths
import questions
import questions2
import score as S
import trend as T

SYS = ["laya", "nimble", "jev"]
LABELS = ["wholly excluded", "conditional", "not an exclusion"]
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html")


def rows_all_epochs(system, name):
    return [json.loads(l) for l in open(f"{paths.RAW}/{system}/{name}.jsonl") if "error" not in l]


def benchmark(name):
    items = {i: {"id": i, "state": st, "gold": g} for i, st, g in datasets.load(name)}
    for s in SYS:
        for r in rows_all_epochs(s, name):
            key = s if r.get("epoch", 0) == 0 else f"{s}_repeat"
            items[r["id"]][key] = round(r["noul"], 4)
    summary = {}
    for s in SYS:
        R = [x for x in items.values() if x["gold"] is not None and s in x]
        p = np.array([x[s] for x in R]); y = np.array([x["gold"] for x in R])
        summary[s] = {"n": len(R), "auroc": round(float(S.auroc(p, y)), 3),
                      "accuracy": round(float(((p > .5).astype(int) == y).mean()), 3),
                      "says_yes": round(float((p > .5).mean()), 3)}
    q, qv = questions2.lookup(name)
    return {"question": {"instructions": q["instructions"], "criteria": q["criteria"]}, "questions_version": qv,
            "summary": summary, "items": sorted(items.values(), key=lambda x: x["id"])}


def eligibility():
    local = T.rows("local")
    hosted = {json.loads(l)["row"]: json.loads(l) for l in open(f"{paths.RAW}/jev/strictness.jsonl")}
    mix = {"laya": collections.Counter(r["label"] for r in local),
           "jev": collections.Counter(h["label"] for h in hosted.values() if "label" in h)}
    agree = collections.Counter()
    for i, r in enumerate(local):
        if i in hosted and "label" in hosted[i]:
            agree[(r["label"], hosted[i]["label"])] += 1
    trend = {}
    for src, key in (("local", "laya"), ("hosted", "jev")):
        out, _ = T.table(src)
        trend[key] = {t: [round(v, 1) for v in vals] for t, vals in out.items()}
    return {"n": len(local), "labels": LABELS,
            "mix": {s: [mix[s][l] for l in LABELS] for s in mix},
            "agreement": [[agree[(a, b)] for b in LABELS] for a in LABELS],
            "trend": trend}


def main():
    data = {"generated": datetime.date.today().isoformat(),
            "questions_version": f"{questions.VERSION} (round 1), {questions2.VERSION} (round 2)",
            "systems": {"laya": "laya-mlx 0.2.0 (~0.4B, local)",
                        "nimble": "Bespoke-Nimble-9B bd792f4 (local GPU)",
                        "jev": "Jev jev-1.13.0 (hosted)"},
            "rounds": {"1": datasets.SETS, "2": datasets.SETS2},
            "sets": {n: benchmark(n) for n in datasets.SETS + datasets.SETS2},
            "eligibility": eligibility()}
    html = open(TEMPLATE).read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    out = os.path.join(paths.ROOT, "dashboard")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "index.html"), "w").write(html)
    print(f"{out}/index.html  {len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
