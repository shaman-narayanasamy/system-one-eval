"""Fetch the expansion benchmarks (question version 2) into <data root>/data/, pinned, and record
each in data/MANIFEST.json. The four original sets are left untouched.

    .venv/bin/python fetch_data.py

Hugging Face and GitHub sources are pinned to a commit. openFDA is a live API: the snapshot is
fixed by a report-date window and the fetch time is recorded; re-fetching later can differ
(FDA reclassifies or terminates recalls), so the fetched file, not the query, is the dataset.
"""
import collections
import csv
import datetime
import io
import json
import os
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

from paths import DATA

LEGALBENCH = ["privacy_policy_qa", "privacy_policy_entailment", "opp115_third_party_sharing_collection",
              "opp115_data_retention", "insurance_policy_interpretation"]
WCB = ("gtfintechlab/all_annotated_sentences_25000", "5768")      # first of the three published seeds
PHEE = ("ZhaoyueSun/PHEE", "data/json/test.json")
FDA_WINDOW = ("20260101", "20260930")
FDA_TYPES = ["drug", "device", "food"]


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def write(name, rows, entry):
    path = f"{DATA}/{name}.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    return {**entry, "n": len(rows), "path": f"data/{name}.jsonl"}


def legalbench():
    rev = HfApi().dataset_info("nguha/legalbench").sha
    out = []
    for task in LEGALBENCH:
        f = hf_hub_download("nguha/legalbench", f"data/{task}/test.tsv", repo_type="dataset", revision=rev)
        rows = list(csv.DictReader(open(f), delimiter="\t"))
        out.append(write(f"legalbench-{task}.test", rows, {
            "dataset": "nguha/legalbench", "config": task, "split": "test", "revision": rev,
            "columns": list(rows[0]), "labels": dict(collections.Counter(r["answer"] for r in rows))}))
    return out


def wcb():
    import pandas as pd
    repo, cfg = WCB
    rev = HfApi().dataset_info(repo).sha
    f = hf_hub_download(repo, f"{cfg}/test-00000-of-00001.parquet", repo_type="dataset", revision=rev)
    rows = pd.read_parquet(f).rename(columns={"__index_level_0__": "source_index"}).to_dict("records")
    return [write("wcb-5768.test", rows, {
        "dataset": repo, "config": cfg, "split": "test", "revision": rev, "columns": list(rows[0]),
        "labels": {k: dict(collections.Counter(r[k] for r in rows))
                   for k in ("stance_label", "time_label", "certain_label")}})]


def phee():
    repo, path = PHEE
    sha = json.loads(get(f"https://api.github.com/repos/{repo}/commits/master"))["sha"]
    rows = [json.loads(l) for l in get(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}").decode().splitlines() if l.strip()]
    rows = [{"id": r["id"], "context": r["context"],
             "event_types": sorted({e["event_type"] for a in r["annotations"] for e in a["events"]})} for r in rows]
    return [write("phee.test", rows, {
        "dataset": f"github.com/{repo}", "config": path, "split": "test", "revision": sha,
        "columns": list(rows[0]), "labels": dict(collections.Counter("+".join(r["event_types"]) for r in rows))})]


def openfda():
    lo, hi = FDA_WINDOW
    fetched = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    keep, raw_n = {}, 0
    for t in FDA_TYPES:
        skip = 0
        while True:
            url = (f"https://api.fda.gov/{t}/enforcement.json?search=report_date:[{lo}+TO+{hi}]"
                   f"&sort=recall_number.exact:asc&limit=1000&skip={skip}")
            res = json.loads(get(url))["results"]
            for r in res:
                raw_n += 1
                if r["classification"] not in ("Class I", "Class II", "Class III"):
                    continue
                key = (t, r["event_id"], r["classification"])      # one product per recall event and class
                keep.setdefault(key, {"product_type": t, **{k: r.get(k, "") for k in (
                    "recall_number", "event_id", "classification", "reason_for_recall",
                    "product_description", "report_date", "recall_initiation_date", "status")}})
            if len(res) < 1000:
                break
            skip += 1000
    rows = sorted(keep.values(), key=lambda r: r["recall_number"])
    return [write("openfda-enforcement-2026", rows, {
        "dataset": "api.fda.gov/{drug,device,food}/enforcement", "config": f"report_date {lo}-{hi}",
        "split": "all", "revision": f"fetched {fetched}", "records_before_dedup": raw_n,
        "columns": list(rows[0]),
        "labels": dict(collections.Counter(f"{r['product_type']} {r['classification']}" for r in rows))})]


def main():
    man_path = f"{DATA}/MANIFEST.json"
    man = json.load(open(man_path))
    new = legalbench() + wcb() + phee() + openfda()
    paths_new = {e["path"] for e in new}
    man = [e for e in man if e["path"] not in paths_new] + new
    json.dump(man, open(man_path, "w"), indent=1, default=str)
    for e in new:
        print(f"{e['path']:60s} {e['n']:6d}  {e['revision'][:40]}")


if __name__ == "__main__":
    main()
