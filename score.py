"""Score the raw local-model rows against the analysis plan. numpy only.

    .venv/bin/python score.py            # prints the report and writes results/report-laya.md
"""
import json
import math
import os

import numpy as np

import datasets
from paths import RAW

RNG = np.random.default_rng(20260929)
B = 2000          # bootstrap resamples
FLOOR = 0.005     # log-loss floor (plan)
BINS = 15


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ece(p, y, bins=BINS):
    """Binary ECE on the probability of the predicted class (reliability of max-probability)."""
    conf = np.maximum(p, 1 - p)
    correct = ((p > 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def ece_noise_floor(p, reps=200):
    """ECE of a perfectly calibrated model with these same predicted probabilities."""
    return float(np.mean([ece(p, (RNG.random(len(p)) < p).astype(int)) for _ in range(reps)]))


def auroc(score, label):
    """Probability a random positive outranks a random negative (ties count half)."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    s = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(s):                      # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def logistic(X, y, iters=50):
    """IRLS logistic regression; returns coefficients and standard errors."""
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ b))
        W = np.clip(mu * (1 - mu), 1e-9, None)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


def boot(fn, *arrs):
    n = len(arrs[0])
    vals = []
    for _ in range(B):
        i = RNG.integers(0, n, n)
        v = fn(*(a[i] for a in arrs))
        if not math.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5])


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U, normal approximation with tie correction."""
    x = np.concatenate([a, b])
    r = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort") + 1.0
    # tie-average ranks
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    n1, n2 = len(a), len(b)
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    t = (cnt ** 3 - cnt).sum()
    sd = math.sqrt(n1 * n2 / 12 * ((n1 + n2 + 1) - t / ((n1 + n2) * (n1 + n2 - 1))))
    z = (u - n1 * n2 / 2) / sd
    return u, z, math.erfc(abs(z) / math.sqrt(2))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    m, running = len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


SYSTEM = os.environ.get("SYSTEM", "laya")
ROUND = os.environ.get("SETS", "v1")         # v2: 2026-09-30 expansion; v3: post-release paper set
V2 = ROUND in ("v2", "v3")                   # later rounds share the gold-None analysis below
NAMES = {"v2": datasets.SETS2, "v3": datasets.SETS3}.get(ROUND, ["sara", "contract_nli", "pubmedqa", "injection"])
SUFFIX = f"-{ROUND}" if V2 else ""


def load(name, system=None):
    """Rows for one set. Hosted rows: epoch 0 only (epoch 1 is the repeatability pass)."""
    system = system or SYSTEM
    rows = [json.loads(line) for line in open(f"{RAW}/{system}/{name}.jsonl")]
    rows = [r for r in rows if "error" not in r and r.get("epoch", 0) == 0]
    return sorted(rows, key=lambda r: r["id"])


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    meta = load(NAMES[0])[0]
    say(f"# System One model on regulated-domain text: {SYSTEM}")
    say()
    if SYSTEM == "laya":
        say(f"System `{meta['system']}` {meta['package']}, weights `{meta['weights']}` @ `{meta['snapshot'][:10]}`, "
            f"questions `{meta['questions_version']}`, window {meta['max_len']} tokens. "
            f"Threshold 0.5. Bootstrap {B}, seed 20260929.")
    elif SYSTEM == "jev":
        say(f"System `{meta['system']}`, model `{meta['model']}` (requested `{meta['requested_model']}`), "
            f"SDK {meta['sdk']}, questions `{meta['questions_version']}`, epoch 0. "
            f"Threshold 0.5. Bootstrap {B}, seed 20260929.")
    else:
        say(f"System `{meta['system']}`, revision `{meta['revision'][:10]}`, Nimble code "
            f"`{meta['nimble_commit'][:7]}`, questions `{meta['questions_version']}`, GPU server A100. "
            f"Threshold 0.5. Bootstrap {B}, seed 20260929.")
    say()
    say("| set | n | accuracy [95% CI] | always-yes/no baseline | says yes | AUROC p vs gold [95% CI] | Brier | ECE (floor) | slope [95% CI] | AUROC conf→correct | truncated |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    length_rows, slope_p = [], {}
    for name in NAMES:
        path = f"{RAW}/{SYSTEM}/{name}.jsonl"
        if not os.path.exists(path):
            continue
        rows = [r for r in load(name) if r["gold"] is not None]
        p = np.array([r["noul"] for r in rows]); y = np.array([r["gold"] for r in rows])
        correct = ((p > 0.5).astype(int) == y).astype(int)
        k, n = correct.sum(), len(y)
        lo, hi = wilson(k, n)
        brier = float(np.mean((p - y) ** 2))
        pc = np.clip(p, FLOOR, 1 - FLOOR)
        ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
        e, floor = ece(p, y), ece_noise_floor(p)
        logit = np.log(pc / (1 - pc))
        (a0, a1), (_, s1) = logistic(logit[:, None], y)
        conf = np.maximum(p, 1 - p)
        au = auroc(conf, correct)
        trunc = sum(r.get("truncated", False) for r in rows)
        base = max(y.mean(), 1 - y.mean())
        disc = auroc(p, y)
        dlo, dhi = boot(auroc, p, y)
        say(f"| {name} | {n} | {k/n:.1%} [{lo:.1%}, {hi:.1%}] | {base:.1%} | {(p > 0.5).mean():.1%} | "
            f"{disc:.2f} [{dlo:.2f}, {dhi:.2f}] | {brier:.3f} | "
            f"{e:.3f} ({floor:.3f}) | {a1:.2f} [{a1-1.96*s1:.2f}, {a1+1.96*s1:.2f}] | {au:.2f} | "
            f"{trunc} ({trunc/n:.0%}) |")
        for r, c in zip(rows, correct):
            n_tok = r.get("state_tokens") or r.get("input_tokens")
            if n_tok:
                length_rows.append((name, math.log(max(1, n_tok)), int(r.get("truncated", False)), c))

    say()
    say("Always-yes/no baseline: accuracy of answering the majority label every time. "
        "AUROC p vs gold: whether the probability separates true from false items at all (0.5 = chance); "
        "added after first results, see plan deviations.")
    say("Slope: calibration slope of the logit (1 = calibrated, <1 overconfident, >1 underconfident). "
        "AUROC: does higher stated certainty separate right from wrong answers (0.5 = no).")

    # --- input length (plan: correctness vs log state length), per set with enough spread
    say()
    say("## Input length")
    say()
    say("| set | log-length coefficient [95% CI] | p | truncated accuracy | untruncated accuracy |")
    say("|---|---|---|---|---|")
    ps, keep = [], []
    for name in sorted({r[0] for r in length_rows}):
        R = [r for r in length_rows if r[0] == name]
        x = np.array([r[1] for r in R]); c = np.array([r[3] for r in R]); tr = np.array([r[2] for r in R])
        (b0, b1), (_, s1) = logistic(x[:, None], c)
        pval = math.erfc(abs(b1 / s1) / math.sqrt(2))
        ps.append(pval); keep.append(name)
        ta = f"{c[tr==1].mean():.1%} (n={int(tr.sum())})" if tr.sum() else "—"
        ua = f"{c[tr==0].mean():.1%} (n={int((tr==0).sum())})"
        say(f"| {name} | {b1:.2f} [{b1-1.96*s1:.2f}, {b1+1.96*s1:.2f}] | {pval:.3g} | {ta} | {ua} |")
    if not ps:
        say("No token counts recorded for this system; length analysis not run.")
    adj = holm(np.array(ps)) if ps else []
    say()
    say("Holm-adjusted p: " + ", ".join(f"{n} {a:.3g}" for n, a in zip(keep, adj)))

    # --- PubMedQA maybe (plan: Noul on `maybe` items centred near 0.5?)
    if not V2 and os.path.exists(f"{RAW}/{SYSTEM}/pubmedqa.jsonl"):
        R = load("pubmedqa")
        m = np.array([r["noul"] for r in R if r["gold"] is None])
        yn = np.array([r["noul"] for r in R if r["gold"] is not None])
        dm, dyn = np.abs(m - 0.5), np.abs(yn - 0.5)
        u, z, pv = mann_whitney(dm, dyn)
        say()
        say("## PubMedQA `maybe`")
        say()
        say(f"`maybe` items n={len(m)}: median Noul {np.median(m):.2f}, median distance from 0.5 "
            f"{np.median(dm):.2f}. yes/no items n={len(yn)}: median distance {np.median(dyn):.2f}. "
            f"Mann-Whitney on distance from 0.5: z={z:.2f}, p={pv:.3g}. "
            f"Share of `maybe` items within 0.4–0.6: {np.mean(dm <= 0.1):.1%}.")

    # --- gold-None items in version 2 (plan: Noul on ambiguous / neutral / both vs yes/no items)
    if V2:
        say()
        say("## Items without a yes/no gold label")
        say()
        say("Insurance: coverage ambiguous. WCB stance: neutral or irrelevant. PHEE: both effect types. "
            "Distance from 0.5 compared with yes/no items of the same set (Mann-Whitney, Holm across sets).")
        say()
        say("| set | n | median Noul | median distance from 0.5 | yes/no median distance | z | p | Holm p | share within 0.4-0.6 |")
        say("|---|---|---|---|---|---|---|---|---|")
        out, ps = [], []
        for name in NAMES:
            R = load(name)
            m = np.array([r["noul"] for r in R if r["gold"] is None])
            if not len(m):
                continue
            yn = np.array([r["noul"] for r in R if r["gold"] is not None])
            dm, dyn = np.abs(m - 0.5), np.abs(yn - 0.5)
            u, z, pv = mann_whitney(dm, dyn)
            out.append((name, len(m), np.median(m), np.median(dm), np.median(dyn), z, pv, np.mean(dm <= 0.1)))
            ps.append(pv)
        for (name, n, med, dmed, dynmed, z, pv, near), pa in zip(out, holm(np.array(ps)) if ps else []):
            say(f"| {name} | {n} | {med:.2f} | {dmed:.2f} | {dynmed:.2f} | {z:.2f} | {pv:.3g} | {pa:.3g} | {near:.1%} |")

    open(f"results/report-{SYSTEM}{SUFFIX}.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
