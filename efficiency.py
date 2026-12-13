"""Efficiency table (plan, 2026-10-07): seconds per item, throughput, tokens, memory, wall time, cost.

Descriptive. Both passes are shown; wall time and local cost use the faster one, because noise on a
shared server only adds time (plan, 2026-10-12). Hosted latency is what a client sees over the network with 8 concurrent requests, not
compute time, and is not like for like with the local figures. Local cost is an estimate: GPU
seconds at a named provider's on-demand A100 80 GB price (set A100_USD_PER_HOUR and its source
below); the runs used an institutional GPU, batch size 1, no speed tuning. Writes
results/report-efficiency.md and results/efficiency.csv.

    .venv/bin/python efficiency.py
"""
import csv
import glob
import json
import os

import numpy as np

import datasets
import score as S

# On-demand list prices per A100 80 GB GPU-hour, three providers (SN, 2026-10-08: AWS as the reference,
# a GPU cloud, and a marketplace). Page reads only; no account was used.
PRICES = [
    ("AWS", 27.447 / 8, "p4de.24xlarge, US East, Linux, US$27.447 per 8-GPU hour; instances.vantage.sh price tracker, 2026-10-08 (AWS's own page is script-rendered)"),
    ("Lambda", 3.99, "A100 SXM 80 GB; lambda.ai/pricing, read 2026-10-08"),
    ("RunPod", 1.59, "Secure Cloud, A100 PCIe 80 GB; runpod.io/pricing, page dated 2026-09-27"),
]
HOSTED_USD_PER_M_INPUT = 0.042   # the rate applied in run_hosted.py

SYS = {"laya": "laya-mlx 0.4B", "gliner_decide": "GLiNER2.5-Decide 340M", "nimble": "Nimble-9B",
       "clef_flash": "Clef-flash 9B", "clef": "Clef 27B", "decider": "Decider 27B", "innerjev": "InnerJev-27B",
       "jev": "Jev (hosted)"}
PASS2 = {"laya": "laya-pass2", "nimble": "nimble-pass2"}   # second pass in a sibling folder; others carry epoch 1
# Answered on 2026-10-12 in a separate short run whose wall time is not in the run files (plan).
TOPUP = {f"epmc-{r['pmcid']}" for r in datasets._rows("epmc-2026-09/items-topup")}
WEIGHTS_GB = {"laya": 0.8, "gliner_decide": 2.0, "nimble": 18.4, "clef_flash": 19.1, "clef": 55.0, "decider": 52.2,
              "innerjev": 54.7, "jev": None}   # on disk; laya and nimble from their snapshots (to verify)


LATER_SETS = {"epmc2026b"}   # answered 2026-10-13 in a separate run; not part of the timed full passes


def rows_of(system, epoch, later=False):
    """Timed rows of one pass, top-up items left out; sets answered in later runs only on request."""
    folder = PASS2[system] if epoch == 1 and system in PASS2 else system
    rows = []
    for f in glob.glob(f"{S.RAW}/{folder}/*.jsonl"):
        if "question_only" in f or "strictness" in f:
            continue
        if not later and os.path.basename(f)[:-6] in LATER_SETS:
            continue
        rows += [r for r in (json.loads(l) for l in open(f)) if "error" not in r and r["id"] not in TOPUP
                 and (system in PASS2 or r.get("epoch", 0) == epoch)]
    return rows


def wall_of(system, epoch, sec):
    """(wall seconds of one pass, note). A run file for that pass, else half of one covering both,
    else the sum of item times."""
    one, both = f"{S.RAW}/{system}/RUN-{epoch}.json", f"{S.RAW}/{system}/RUN.json"
    if os.path.exists(one):
        return json.load(open(one))["wall_seconds"], ""
    if os.path.exists(both):
        return json.load(open(both))["wall_seconds"] / 2, "half of one wall time covering both passes"
    return float(sec.sum()), ("sum of request latencies; 8 concurrent, so wall time is about an eighth"
                              if system == "jev" else "sum of item times")


def main():
    table, counts, csv_rows = [], set(), []
    for s, label in SYS.items():
        passes = []
        for epoch in (0, 1):
            rows = rows_of(s, epoch)
            sec = np.array([r["seconds"] for r in rows])
            passes.append((rows, sec, *wall_of(s, epoch, sec)))
            counts.add(len(rows))
        rows, sec = passes[0][:2]
        tok = sum(r.get("input_tokens") or r.get("state_tokens") or 0 for r in rows)
        wall, note = min((p[2], p[3]) for p in passes)
        run = {}
        for f in glob.glob(f"{S.RAW}/{s}/RUN-0.json") + glob.glob(f"{S.RAW}/{s}/RUN.json"):
            run = json.load(open(f))
        peak = run.get("peak_gpu_gib")
        where = {"laya": "laptop (Apple Silicon)", "jev": "vendor API"}.get(s, "one A100 80 GB")
        if s == "jev":
            cost_s = f"US${tok * HOSTED_USD_PER_M_INPUT / 1e6 / len(rows) * 1000:.3f}"
        elif s == "laya":
            cost_s = "not estimated (laptop)"
        else:
            cost_s = " / ".join(f"{n} US${wall / 3600 * p / len(rows) * 1000:.3f}" for n, p, _ in PRICES) + " (estimates)"
        tok_s = f"{tok:,}" + (" (state only)" if s in ("laya", "gliner_decide") else "") if tok else "not recorded"
        csv_rows.append({"system": s, "items": len(rows), "median_s_pass1": float(np.median(passes[0][1])),
                         "median_s_pass2": float(np.median(passes[1][1])), "wall_s_pass1": passes[0][2],
                         "wall_s_pass2": passes[1][2], "wall_s_faster": wall, "items_per_s": len(rows) / wall,
                         "input_tokens": tok or None, "peak_gpu_gib": peak, "weights_gb": WEIGHTS_GB[s],
                         **{f"usd_per_1000_{n.lower()}": (None if s in ("jev", "laya") else
                                                         wall / 3600 * p / len(rows) * 1000) for n, p, _ in PRICES},
                         "usd_per_1000_hosted": tok * HOSTED_USD_PER_M_INPUT / 1e6 / len(rows) * 1000 if s == "jev" else None})
        both = lambda f: " / ".join(f(p) for p in passes)   # noqa: E731
        table.append(
            f"| {label} | {where} | {both(lambda p: f'{np.median(p[1]):.3f}')} | "
            f"{both(lambda p: f'{np.percentile(p[1], 95):.3f}')} | {both(lambda p: f'{p[2] / 60:.0f}')} min"
            f"{f' ({note})' if note else ''} | {len(rows) / wall:.1f} | {tok_s} | "
            f"{f'{peak:.1f}' if peak else 'not recorded'} | {WEIGHTS_GB[s] if WEIGHTS_GB[s] else 'n/a'} | {cost_s} |")
    assert len(counts) == 1, counts
    lines = []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731
    say(f"# Efficiency (descriptive; two passes over the same {counts.pop():,} items)")
    say()
    say("Values are pass 1 / pass 2. Wall time, items per second and cost use the faster pass: the GPU server "
        "is shared and other jobs can only add time. Local cost = wall-clock hours of that pass × an on-demand "
        "list price per A100 80 GB hour, three providers: "
        + "; ".join(f"{n} US${p:.2f} ({src})" for n, p, src in PRICES) + ". "
        f"Hosted cost = input tokens × US${HOSTED_USD_PER_M_INPUT} per million. Hosted latency includes the network "
        "and 8 concurrent requests, so it is not like for like with the local figures. Local runs: batch size 1, "
        "no speed tuning. Decider's first item includes a one-off kernel compilation (about 100 s) that the "
        "medians exclude by construction and the wall time includes. The eight items added to `epmc2026_sn` on "
        "2026-10-12 were answered in a separate short run and are not timed here.")
    say()
    say("| system | where | median s/item | p95 s/item | wall time | items/s (faster pass) | input tokens | "
        "peak GPU GB | weights GB | cost per 1,000 items (AWS / Lambda / RunPod) |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for t in table:
        say(t)
    os.makedirs("results", exist_ok=True)
    open("results/report-efficiency.md", "w").write("\n".join(lines) + "\n")
    with open("results/efficiency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    per_set()


def per_set():
    """Per set and system: time per item, label flips and cost, for the per-set radar (plan, 2026-10-13)."""
    aws = PRICES[0][1]
    out = []
    for s in SYS:
        p0, p1 = rows_of(s, 0, later=True), rows_of(s, 1, later=True)
        for name in sorted({r["set"] for r in p0}):
            a = {r["id"]: r for r in p0 if r["set"] == name}
            b = {r["id"]: r for r in p1 if r["set"] == name}
            assert set(a) == set(b), (s, name)
            sec = min((np.array([r["seconds"] for r in d.values()]) for d in (a, b)), key=lambda x: x.sum())
            flips = sum((a[i]["noul"] > .5) != (b[i]["noul"] > .5) for i in a)
            tok = sum(r.get("input_tokens") or 0 for r in a.values())
            # local cost from the median item time: one item per run carries a one-off start-up cost
            # (Decider's kernel compilation, about 100 s), which a mean would spread over a small set
            cost = (tok * HOSTED_USD_PER_M_INPUT / 1e6 / len(a) * 1000 if s == "jev"
                    else None if s == "laya" else float(np.median(sec)) / 3600 * aws * 1000)
            out.append({"set": name, "system": s, "items": len(a), "median_s": float(np.median(sec)),
                        "mean_s": float(sec.mean()), "flips": flips, "flip_rate": flips / len(a), "usd_per_1000": cost})
    with open("results/per-set-efficiency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
