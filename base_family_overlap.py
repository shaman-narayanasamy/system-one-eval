"""Does a Qwen base make a SOM agree more with Jev? Post hoc, exploratory (plan entry 2026-11-19).

Main contrast: MedDecider-27B (Qwen3.8-27B) against MedDecider-31B (Gemma-4-31B-it), one maker and
one recipe, on the sets of compare_medical.py where Jev made at least 20 errors at 0.5. Reference
rows: Decider 27B and InnerJev (Qwen, v1). Descriptive v1 rows for the two sub-1B encoders are
written to a separate table and are not used to answer the question (confounded by size).

    .venv/bin/python base_family_overlap.py      # writes results/report-base-family.md
"""
import csv

import numpy as np

import resample as R
import score as S

MED_SETS = ["pubmedqa", "epmc2026", "epmc2026_sn", "epmc2026b", "phee"]
V1_SETS = ["sara", "contract_nli", "pubmedqa", "injection", "privacy_qa", "privacy_entailment",
           "opp_third_party", "opp_retention", "insurance", "openfda", "phee", "wcb_stance",
           "wcb_forward"]   # the 13 core sets (plan, 2026-12-10)
SYS = {"meddecider_27b": "MedDecider-27B (Qwen3.8-27B)", "meddecider_31b": "MedDecider-31B (Gemma-4-31B)",
       "decider": "Decider v1.1 (Qwen3.8-27B)", "innerjev": "InnerJev (Qwen3.8-27B)"}
V1 = {"decider": "Qwen3.8-27B", "innerjev": "Qwen3.8-27B", "clef": "Qwen3.8-27B", "clef_flash": "Qwen3.5-9B",
      "nimble": "Qwen3.5-9B", "laya": "ModernBERT-large", "gliner_decide": "DeBERTa-v3-large"}
BASE = {"meddecider_27b": "Qwen3.8-27B", "meddecider_31b": "Gemma-4-31B-it", "decider": "Qwen3.8-27B", "innerjev": "Qwen3.8-27B"}
NAME = {"meddecider_27b": "MedDecider-27B", "meddecider_31b": "MedDecider-31B", "decider": "Decider v1.1", "innerjev": "InnerJev-27B"}
SEED, MIN_ERR = 20261119, 20


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def measures(p, pj, y):
    wo, wj = (p > .5) != y, (pj > .5) != y
    share = wo[wj].mean() if wj.any() else np.nan
    po = (wo == wj).mean(); pe = wo.mean() * wj.mean() + (1 - wo.mean()) * (1 - wj.mean())
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return np.array([share, wo.mean(), kappa, spearman(p, pj), ((p > .5) == (pj > .5)).mean(), R.auroc(p, y)])


NAMES = ["share of Jev errors also wrong", "expected if independent", "kappa (errors)",
         "Spearman with Jev", "label agreement with Jev", "AUROC"]


def load(name, systems):
    D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None} for s in list(systems) + ["jev"]}
    ids = sorted(set.intersection(*(set(d) for d in D.values())))
    y = np.array([D["jev"][i]["gold"] for i in ids]).astype(int)
    return ids, y, {s: np.array([D[s][i]["noul"] for i in ids], float) for s in D}


def fmt(v, lo, hi):
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    rng = np.random.default_rng(SEED)
    csv_rows = []
    out = ["# Does a Qwen base make a SOM agree more with Jev? (post hoc, exploratory)", "",
           f"Plan entry 2026-11-19. Bootstrap {R.B} resamples, seed {SEED}, cluster where the set has a unit. "
           f"Sets: those of compare_medical.py on which Jev made at least {MIN_ERR} errors at 0.5.", ""]
    for name in MED_SETS:
        ids, y, P = load(name, SYS)
        nerr = int(((P["jev"] > .5) != y).sum())
        if nerr < MIN_ERR:
            out.append(f"- {name}: Jev made {nerr} errors (< {MIN_ERR}); skipped.")
            continue
        g = R.groups(name, ids)
        point = {s: measures(P[s], P["jev"], y) for s in SYS}
        bs = {s: [] for s in SYS}
        for idx in R.indices(len(y), g, R.B, rng):
            for s in SYS:
                bs[s].append(measures(P[s][idx], P["jev"][idx], y[idx]))
        bs = {s: np.array(v) for s, v in bs.items()}
        out += ["", f"## {name} (n = {len(y)}, Jev errors = {nerr})", "",
                "| system | " + " | ".join(NAMES) + " |", "|---" * (len(NAMES) + 1) + "|"]
        for s in SYS:
            cells = [fmt(point[s][k], *np.nanpercentile(bs[s][:, k], [2.5, 97.5])) for k in range(len(NAMES))]
            out.append(f"| {SYS[s]} | " + " | ".join(cells) + " |")
            for k, nm in enumerate(NAMES):
                lo, hi = np.nanpercentile(bs[s][:, k], [2.5, 97.5])
                csv_rows.append({"set": name, "n": len(y), "jev_errors": nerr, "system": NAME[s], "base model": BASE[s], "measure": nm,
                                 "value": point[s][k], "ci_lo": lo, "ci_hi": hi})
        d = bs["meddecider_31b"] - bs["meddecider_27b"]
        dp = point["meddecider_31b"] - point["meddecider_27b"]
        out.append("| **Gemma-31B minus Qwen-27B** | " + " | ".join(
            f"{dp[k]:+.3f} [{np.nanpercentile(d[:, k], 2.5):+.3f}, {np.nanpercentile(d[:, k], 97.5):+.3f}]"
            for k in range(len(NAMES))) + " |")
        for k, nm in enumerate(NAMES):
            csv_rows.append({"set": name, "n": len(y), "jev_errors": nerr, "system": "MedDecider-31B minus MedDecider-27B",
                             "base model": "Gemma-4-31B-it minus Qwen3.8-27B",
                             "measure": nm, "value": dp[k], "ci_lo": np.nanpercentile(d[:, k], 2.5),
                             "ci_hi": np.nanpercentile(d[:, k], 97.5)})
        print(f"{name}: done", flush=True)

    out += ["", "## v1, descriptive only (confounded by size and accuracy)", "",
            "Median over the 13 core sets of each measure against Jev, first pass, no intervals.", "",
            "| system | base | median Spearman with Jev | median label agreement | median kappa (errors, sets with >= 20 Jev errors) |",
            "|---|---|---|---|---|"]
    for s, base in V1.items():
        sp, ag, ka = [], [], []
        for name in V1_SETS:
            ids, y, P = load(name, [s])
            m = measures(P[s], P["jev"], y)
            sp.append(m[3]); ag.append(m[4])
            if ((P["jev"] > .5) != y).sum() >= MIN_ERR:
                ka.append(m[2])
        out.append(f"| {s} | {base} | {np.nanmedian(sp):.3f} | {np.nanmedian(ag):.3f} | {np.nanmedian(ka):.3f} |")
    with open("supplementary/table-S18-base-family.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader(); w.writerows(csv_rows)
    open("results/report-base-family.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
