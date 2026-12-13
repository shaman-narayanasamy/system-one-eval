"""Resampling for the bootstrap: a vectorised AUROC and the cluster map from the plan's robustness
entry (2026-10-07). Items that share a source are resampled as a group where the data name one.
"""
import numpy as np

import datasets

B = 10000   # final reports (plan: 10,000; the reports of 2026-09-30 used 2,000)


def auroc(p, y):
    """Probability a random positive outranks a random negative, ties counted half. Vectorised."""
    y = np.asarray(y)
    p = np.asarray(p, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    _, inv, cnt = np.unique(p[order], return_inverse=True, return_counts=True)
    first = np.cumsum(cnt) - cnt + 1
    ranks = np.empty(len(p))
    ranks[order] = (first + (cnt - 1) / 2)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ranking_errors(p, y):
    """(positive-negative pairs ranked the wrong way, tied pairs, all pairs). For scores at the ceiling,
    where a percentile interval collapses to a point and the raw error count says more."""
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    hi = np.searchsorted(neg, pos, side="right")
    lo = np.searchsorted(neg, pos, side="left")
    return int((len(neg) - hi).sum()), int((hi - lo).sum()), len(pos) * len(neg)


# set -> (data file, id builder as in datasets.py, cluster key). Where a set has two groupings the
# one with fewer groups is used (plan). Sets not listed are resampled by item.
_CLUSTER = {
    "sara": ("legalbench-sara_entailment.test", lambda r: f"sara-{r['index']}", lambda r: r["statute"]),
    "privacy_qa": ("legalbench-privacy_policy_qa.test", lambda r: f"ppqa-{r['index']}", lambda r: r["question"]),
    "privacy_entailment": ("legalbench-privacy_policy_entailment.test", lambda r: f"ppe-{r['index']}",
                           lambda r: r["description"]),
    "wcb_stance": ("wcb-5768.test", lambda r: f"wcb-{r['source_index']}", lambda r: r["bank_name"]),
    "wcb_forward": ("wcb-5768.test", lambda r: f"wcb-{r['source_index']}", lambda r: r["bank_name"]),
    "insurance": ("legalbench-insurance_policy_interpretation.test", lambda r: f"ins-{r['index']}",
                  lambda r: r["policy"]),
    "phee": ("phee.test", lambda r: f"phee-{r['id']}", lambda r: r["id"].split("_")[0]),
    "openfda": ("openfda-enforcement-2026",
                lambda r: f"fda-{r['product_type']}-{r['event_id']}-{r['classification'].split()[-1]}",
                lambda r: r["event_id"]),
}
UNIT = {"sara": "statute", "privacy_qa": "question", "privacy_entailment": "description", "wcb_stance": "bank",
        "wcb_forward": "bank", "insurance": "policy", "phee": "source report", "openfda": "recall event"}


def groups(name, ids):
    """Cluster label per id, or None when the set has no grouping variable."""
    if name not in _CLUSTER:
        return None
    f, key, grp = _CLUSTER[name]
    m = {key(r): grp(r) for r in datasets._rows(f)}
    return np.array([m[i] for i in ids])


def indices(n, grp, nb, rng):
    """Bootstrap index arrays: items, or whole clusters when `grp` is given."""
    if grp is None:
        for _ in range(nb):
            yield rng.integers(0, n, n)
        return
    _, inv = np.unique(grp, return_inverse=True)
    k = int(inv.max()) + 1
    members = [np.flatnonzero(inv == g) for g in range(k)]
    for _ in range(nb):
        yield np.concatenate([members[g] for g in rng.integers(0, k, k)])
