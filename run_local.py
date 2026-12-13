"""Run the local open System One model over every benchmark item. Raw rows only; no scoring here.

One JSONL row per item, written as it completes, so an interrupted run resumes where it stopped.
Records how many state tokens the model could actually see, because its window is 512 tokens in
total (192 for the question prefix), while the hosted model's is 32k.

    .venv/bin/python run_local.py            # all sets
    .venv/bin/python run_local.py sara       # one set
"""
import glob
import importlib.metadata as md
import json
import os
import sys
import time

import datasets
import paths
import questions
import questions2
import questions3
import laya_mlx
from laya_mlx.common import build_sequence, serialize_state

WEIGHTS = "aac6fef/laya-mlx"   # the weights used for the earlier 32,919-criteria run
SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--aac6fef--laya-mlx/snapshots/*"))[0].rsplit("/", 1)[-1]
OUT = f"{paths.RAW}/laya" + os.environ.get("PASS_SUFFIX", "")   # "-pass2": the identical second pass (plan, 2026-10-07)
os.makedirs(OUT, exist_ok=True)

agent = laya_mlx.load(WEIGHTS)
MAX_LEN = agent.cfg.get("max_len", 512)
HEAD = agent.cfg.get("head_max_len", 192)
META = {"system": "laya-mlx", "package": md.version("laya-mlx"), "weights": WEIGHTS,
        "snapshot": SNAP, "questions_version": questions.VERSION, "max_len": MAX_LEN}
print(json.dumps(META), file=sys.stderr)


def visible(state, q):
    """(state tokens, state tokens the model actually saw)."""
    qq = {"t": q["type"], "ins": q["instructions"], "crit": q.get("criteria")}
    full = len(agent.tok(serialize_state(state), add_special_tokens=False)["input_ids"])
    ids, _ = build_sequence(agent.tok, state, qq, MAX_LEN, HEAD)
    prefix, _ = build_sequence(agent.tok, "", qq, MAX_LEN, HEAD)
    return full, max(0, len(ids) - len(prefix))


for name in datasets.expand(sys.argv[1:]):
    path = f"{OUT}/{name}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["id"] for line in open(path)}
    q, qv = questions3.lookup(name)
    items = [it for it in datasets.load(name) if it[0] not in done]
    t0 = time.time()
    with open(path, "a") as out:
        for i, (iid, state, gold) in enumerate(items, 1):
            t = time.time()
            ans = agent.predict(state, {"q": q})["answers"]["q"]
            full, seen = visible(state, q)
            out.write(json.dumps({**META, "questions_version": qv, "set": name, "id": iid, "gold": gold,
                                  "noul": ans.get("noul"), "state_tokens": full,
                                  "state_tokens_seen": seen, "truncated": seen < full,
                                  "seconds": round(time.time() - t, 4)}) + "\n")
            out.flush()
    n = len(done) + len(items)
    print(f"{name}: {len(items)} new, {n} total, {time.time() - t0:.0f}s", file=sys.stderr)
