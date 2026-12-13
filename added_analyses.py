"""The three analyses added to the plan on 2026-10-07, for every open system against hosted Jev,
with the robustness additions of the same day (cluster bootstrap, intervals, leave-one-set-out).

1. Pooled AUROC difference to Jev across the 13 core sets (random effects, Hartung-Knapp), margin 0.05;
   leave-one-set-out, without wcb_forward, and with the four privacy-policy sets collapsed.
2. Held-out thresholds and Platt scaling (5-fold stratified CV x 20) with a bootstrap interval on the
   paired gain, and threshold transfer between sets.
3. Error overlap with Jev at the 0.5 threshold, with bootstrap intervals.

Pre-specified for systems added on 2026-10-07; post hoc for laya-mlx, Nimble-9B and hosted Jev.
Resampling units and resample count from resample.py. numpy only.

    .venv/bin/python added_analyses.py      # writes results/report-added.md
"""
import csv
import os

import numpy as np

import datasets
import resample as R
import score as S

SEED = 20261007
SETS = ["sara", "contract_nli", "pubmedqa", "injection"] + datasets.SETS2   # the 13 core sets
# `epmc2026` (PubMed post-base) left the main analysis on 2026-12-10 (plan): it is a memorisation control.
# It is still drawn in every loop below and then dropped, so that the random stream, and with it every
# per-set number of the 13 core sets, stays identical to the 14-set run.
DRAWN = SETS + ["epmc2026"]
ORDER = ["laya", "gliner_decide", "nimble", "clef_flash", "clef", "decider", "innerjev"]
PRIVACY = ["privacy_qa", "privacy_entailment", "opp_third_party", "opp_retention"]
MARGIN, MIN_N, FOLDS, REPEATS = 0.05, 200, 5, 20
T975 = [None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
        2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086]       # two-sided 95% t quantile by df


def paired(system, name):
    """(ids, gold, p_system, p_jev) on the items both systems answered, gold known."""
    D = {s: {r["id"]: r for r in S.load(name, s) if r["gold"] is not None} for s in (system, "jev")}
    ids = sorted(set(D[system]) & set(D["jev"]))
    y = np.array([D["jev"][i]["gold"] for i in ids]).astype(int)
    return ids, y, *(np.array([D[s][i]["noul"] for i in ids], dtype=float) for s in (system, "jev"))


def complete(system):
    return all(os.path.exists(f"{S.RAW}/{system}/{n}.jsonl") for n in DRAWN)


def meta(d, v):
    """DerSimonian-Laird random effects with a Hartung-Knapp interval; returns a dict."""
    v = np.maximum(np.asarray(v, float), 1e-8)
    d = np.asarray(d, float)
    k, w = len(d), 1 / v
    q = float((w * (d - (w * d).sum() / w.sum()) ** 2).sum())
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (v + tau2)
    mu = float((w * d).sum() / w.sum())
    var = float((w * (d - mu) ** 2).sum() / ((k - 1) * w.sum()))
    ci = T975[k - 1] * var ** 0.5
    pi = T975[k - 2] * (tau2 + var) ** 0.5
    return {"mu": mu, "ci": (mu - ci, mu + ci), "pi": (mu - pi, mu + pi),
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0, "tau": tau2 ** 0.5}


def pooled(system, rng):
    """Analysis 1. Per-set rows (name, n, d, lo, hi, se, within, unit) and the summaries."""
    rows = []
    for name in DRAWN:
        ids, y, p, pj = paired(system, name)
        grp = R.groups(name, ids)
        d = R.auroc(p, y) - R.auroc(pj, y)
        bs = np.array([R.auroc(p[i], y[i]) - R.auroc(pj[i], y[i]) for i in R.indices(len(y), grp, R.B, rng)])
        bs = bs[~np.isnan(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append((name, len(y), d, lo, hi, float(np.std(bs, ddof=1)), -MARGIN < lo and hi < MARGIN,
                     R.UNIT.get(name, "item")))
    rows = [r for r in rows if r[0] in SETS]
    d = np.array([r[2] for r in rows])
    v = np.array([r[5] for r in rows]) ** 2
    out = {"all": meta(d, v)}
    loo = [meta(np.delete(d, j), np.delete(v, j))["mu"] for j in range(len(d))]
    out["loo_range"] = (min(loo), max(loo))
    keep = [j for j, r in enumerate(rows) if r[0] != "wcb_forward"]
    out["no_wcb_forward"] = meta(d[keep], v[keep])
    pj = [j for j, r in enumerate(rows) if r[0] in PRIVACY]
    oj = [j for j, r in enumerate(rows) if r[0] not in PRIVACY]
    out["privacy_collapsed"] = meta(np.append(d[oj], d[pj].mean()), np.append(v[oj], v[pj].mean() / len(pj)))
    return rows, out


def best_threshold(p, y):
    """Accuracy-maximising cut (predict yes when p > cut); ties go to the cut nearest 0.5."""
    u = np.unique(p)
    cuts = np.concatenate([[-0.01], (u[:-1] + u[1:]) / 2, [1.01]])
    order = np.argsort(p)
    ys = y[order]
    below = np.searchsorted(p[order], cuts, side="right")
    neg_below = np.concatenate([[0], np.cumsum(1 - ys)])[below]
    pos_above = y.sum() - np.concatenate([[0], np.cumsum(ys)])[below]
    acc = (neg_below + pos_above) / len(y)
    top = np.flatnonzero(acc >= acc.max() - 1e-12)
    return float(cuts[top[np.argmin(np.abs(cuts[top] - 0.5))]])


def logit(p):
    pc = np.clip(p, S.FLOOR, 1 - S.FLOOR)
    return np.log(pc / (1 - pc))


def platt(p, y):
    """Platt scaling with Platt's smoothed targets, so separable data cannot diverge."""
    n1, n0 = y.sum(), len(y) - y.sum()
    t = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    (a, b), _ = S.logistic(logit(p)[:, None], t)
    return lambda q: 1 / (1 + np.exp(-(a + b * logit(q))))


def heldout(p, y, rng):
    """Analysis 2 for one system and set. Returns per-item mean correctness at the fitted cut (over
    repeats), correctness at 0.5, and the mean ECE before and after scaling."""
    hit = np.zeros(len(y))
    e0 = e1 = 0.0
    for _ in range(REPEATS):
        fold = np.empty(len(y), dtype=int)
        for cls in (0, 1):
            idx = rng.permutation(np.flatnonzero(y == cls))
            fold[idx] = np.arange(len(idx)) % FOLDS
        pred_t, p_scaled = np.empty(len(y), dtype=bool), np.empty(len(y))
        for f in range(FOLDS):
            tr, te = fold != f, fold == f
            pred_t[te] = p[te] > best_threshold(p[tr], y[tr])
            p_scaled[te] = platt(p[tr], y[tr])(p[te])
        hit += (pred_t == y)
        e0 += S.ece(p, y)
        e1 += S.ece(p_scaled, y)
    return hit / REPEATS, ((p > 0.5) == y).astype(float), e0 / REPEATS, e1 / REPEATS


def overlap(system, rng):
    """Analysis 3 rows: (set, n, Jev errors, share also wrong [CI], expected if independent, kappa [CI])."""
    rows = []
    for name in DRAWN:
        ids, y, p, pj = paired(system, name)
        wo, wj = (p > 0.5) != y, (pj > 0.5) != y
        grp = R.groups(name, ids)

        def share(a, b):
            return a[b].mean() if b.any() else float("nan")

        def kappa(a, b):
            po = (a == b).mean()
            pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
            return (po - pe) / (1 - pe) if pe < 1 else float("nan")

        bs = np.array([(share(wo[i], wj[i]), kappa(wo[i], wj[i])) for i in R.indices(len(y), grp, R.B, rng)])
        ci = lambda c: np.nanpercentile(bs[:, c], [2.5, 97.5])   # noqa: E731
        rows.append((name, len(y), int(wj.sum()), share(wo, wj), ci(0), wo.mean(), kappa(wo, wj), ci(1)))
    return [r for r in rows if r[0] in SETS]


def main():
    rng = np.random.default_rng(SEED)
    systems = [s for s in ORDER if complete(s)]
    lines = []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731
    say("# Added analyses (plan entries of 2026-10-07)")
    say()
    say(f"Open systems with all {len(SETS)} core sets: {', '.join(systems)}. Reference: hosted Jev, epoch 0. Seed {SEED}, "
        f"{R.B} bootstrap resamples; whole clusters are resampled where a set has a unit (statute, question, "
        "description, bank, policy, source report, recall event), items otherwise. Post hoc for laya and nimble; "
        "pre-specified for the systems added on 2026-10-07.")
    say()
    say("## 1. Pooled AUROC difference to Jev (random effects, Hartung-Knapp)")
    say()
    say("| system | pooled difference [95% CI] | 95% prediction interval | I² | τ | sets within ±0.05 | "
        "leave-one-set-out range | without wcb_forward | privacy sets collapsed |")
    say("|---|---|---|---|---|---|---|---|---|")
    per_set, pooled_csv = {}, []
    for s in systems:
        rows, m = pooled(s, rng)
        per_set[s] = rows
        a = m["all"]
        for variant in ("all", "no_wcb_forward", "privacy_collapsed"):
            v = m[variant]
            pooled_csv.append({"system": s, "variant": variant, "mu": v["mu"], "lo": v["ci"][0], "hi": v["ci"][1],
                               "pi_lo": v["pi"][0], "pi_hi": v["pi"][1], "i2": v["i2"], "tau": v["tau"],
                               "loo_min": m["loo_range"][0], "loo_max": m["loo_range"][1],
                               "sets_within": sum(r[6] for r in rows)})
        say(f"| {s} | {a['mu']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}] | [{a['pi'][0]:+.3f}, {a['pi'][1]:+.3f}] "
            f"| {a['i2']:.0%} | {a['tau']:.3f} | {sum(r[6] for r in rows)} of {len(SETS)} | "
            f"{m['loo_range'][0]:+.3f} to {m['loo_range'][1]:+.3f} | {m['no_wcb_forward']['mu']:+.3f} "
            f"[{m['no_wcb_forward']['ci'][0]:+.3f}, {m['no_wcb_forward']['ci'][1]:+.3f}] | "
            f"{m['privacy_collapsed']['mu']:+.3f} [{m['privacy_collapsed']['ci'][0]:+.3f}, {m['privacy_collapsed']['ci'][1]:+.3f}] |")
        print(f"  pooled {s} done", flush=True)
    say()
    say("Per set, AUROC difference to Jev [95% CI]; * = CI inside the margin.")
    say()
    say("| set | n | unit | " + " | ".join(systems) + " |")
    say("|---|---|---|" + "---|" * len(systems))
    for j, name in enumerate(SETS):
        cells = [f"{r[2]:+.3f} [{r[3]:+.3f}, {r[4]:+.3f}]{'*' if r[6] else ''}" for r in (per_set[s][j] for s in systems)]
        say(f"| {name} | {per_set[systems[0]][j][1]} | {per_set[systems[0]][j][7]} | " + " | ".join(cells) + " |")

    say()
    say("## 2. Held-out thresholds and Platt scaling")
    say()
    say(f"Sets with at least {MIN_N} scored items. {FOLDS}-fold stratified CV, {REPEATS} repeats. Gain = out-of-fold "
        "accuracy at the fitted cut minus accuracy at 0.5, paired on items, with a bootstrap interval (same units).")
    say()
    say("| system | set | n | accuracy at 0.5 | at fitted cut | gain [95% CI] | ECE | ECE after scaling |")
    say("|---|---|---|---|---|---|---|---|")
    transfer, heldout_csv = {}, []
    for s in systems + ["jev"]:
        data, own = {}, {}
        for name in DRAWN:
            rows = [r for r in S.load(name, s) if r["gold"] is not None]
            if len(rows) < MIN_N:
                continue
            ids = [r["id"] for r in rows]
            p = np.array([r["noul"] for r in rows], dtype=float)
            y = np.array([r["gold"] for r in rows]).astype(int)
            ht, h5, e0, e1 = heldout(p, y, rng)
            grp = R.groups(name, ids)
            g = ht - h5
            bs = [g[i].mean() for i in R.indices(len(y), grp, R.B, rng)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            if name not in SETS:
                continue
            data[name], own[name] = (p, y), ht.mean()
            heldout_csv.append({"system": s, "set": name, "n": len(y), "acc_05": h5.mean(), "acc_cut": ht.mean(),
                                "gain": g.mean(), "lo": lo, "hi": hi, "ece": e0, "ece_scaled": e1})
            say(f"| {s} | {name} | {len(y)} | {h5.mean():.1%} | {ht.mean():.1%} | {g.mean():+.1%} [{lo:+.1%}, {hi:+.1%}] "
                f"| {e0:.3f} | {e1:.3f} |")
        cuts = {n: best_threshold(*data[n]) for n in data}
        transfer[s] = [(a, b, ((data[b][0] > cuts[a]) == data[b][1]).mean() - own[b])
                       for a in data for b in data if a != b]
        print(f"  held-out {s} done", flush=True)
    say()
    say("Transfer: cut fitted on all of set A, applied to set B; change in accuracy against B's own held-out cut.")
    say()
    say("| system | ordered pairs | median change | worst change (A to B) | pairs losing more than 5 points |")
    say("|---|---|---|---|---|")
    for s, tr in transfer.items():
        ch = np.array([t[2] for t in tr])
        w = tr[int(np.argmin(ch))]
        say(f"| {s} | {len(tr)} | {np.median(ch):+.1%} | {w[2]:+.1%} ({w[0]} to {w[1]}) | {(ch < -0.05).sum()} |")

    say()
    say("## 3. Error overlap with Jev (0.5 threshold; descriptive)")
    say()
    say("| system | set | n | Jev errors | share the open system also gets wrong [95% CI] | expected if independent | kappa [95% CI] |")
    say("|---|---|---|---|---|---|---|")
    overlap_csv = []
    for s in systems:
        for name, n, ej, sh, shci, exp, k, kci in overlap(s, rng):
            overlap_csv.append({"system": s, "set": name, "n": n, "jev_errors": ej, "share": sh, "lo": shci[0],
                                "hi": shci[1], "expected": exp, "kappa": k, "kappa_lo": kci[0], "kappa_hi": kci[1]})
            say(f"| {s} | {name} | {n} | {ej} | {sh:.1%} [{shci[0]:.1%}, {shci[1]:.1%}] | {exp:.1%} | "
                f"{k:.2f} [{kci[0]:.2f}, {kci[1]:.2f}] |")
        print(f"  overlap {s} done", flush=True)
    open("results/report-added.md", "w").write("\n".join(lines) + "\n")
    tables = {"pooled": pooled_csv, "heldout": heldout_csv, "overlap": overlap_csv,
              "transfer": [{"system": s, "from": a, "to": b, "change": c} for s, tr in transfer.items() for a, b, c in tr]}
    for name, rows in tables.items():   # the same numbers as the report, unrounded, for figures
        with open(f"results/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
