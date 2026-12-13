"""Run hosted Jev over every benchmark item: same items, same frozen questions as run_local.py.

Pinned to the versioned model id. Two identical passes (epoch 0 and 1) for repeatability.
Resumes from existing rows. Reads TYPESAFE_API_KEY from the environment or .env; never prints it.

    .venv/bin/python run_hosted.py
"""
import asyncio
import json
import os
import sys
import time

if not os.environ.get("TYPESAFE_API_KEY") and os.path.exists(".env"):
    for line in open(".env"):
        k, _, v = line.strip().partition("=")
        if k == "TYPESAFE_API_KEY" and v:
            os.environ[k] = v.strip().strip('"').strip("'")

import importlib.metadata as md

from typesafe_sdk import AsyncTypeSafeClient, Noul

import datasets
import paths
import questions
import questions2
import questions3

MODEL = "jev-1.13.0"
EPOCHS = (0, 1)
CONCURRENCY = 8
OUT = f"{paths.RAW}/jev"
os.makedirs(OUT, exist_ok=True)
META = {"system": "jev-hosted", "sdk": md.version("typesafe-sdk"), "requested_model": MODEL,
        "questions_version": questions.VERSION}


async def main():
    sem = asyncio.Semaphore(CONCURRENCY)
    totals = {"calls": 0, "input_tokens": 0, "errors": 0}
    async with AsyncTypeSafeClient(model=MODEL) as client:
        for name in datasets.expand(sys.argv[1:]):
            path = f"{OUT}/{name}.jsonl"
            done = set()
            if os.path.exists(path):
                done = {(json.loads(l)["id"], json.loads(l)["epoch"]) for l in open(path)}
            q, qv = questions3.lookup(name)
            question = {"q": Noul(instructions=q["instructions"], criteria=q["criteria"])}
            jobs = [(e, it) for e in EPOCHS for it in datasets.load(name) if (it[0], e) not in done]
            out = open(path, "a")
            t0 = time.time()

            async def one(epoch, item):
                iid, state, gold = item
                async with sem:
                    t = time.time()
                    try:
                        r = (await client.system_one(state=state, questions=question)).model_dump()
                    except Exception as e:  # recorded, never silently dropped
                        totals["errors"] += 1
                        out.write(json.dumps({**META, "questions_version": qv, "set": name, "id": iid, "epoch": epoch,
                                              "gold": gold, "error": repr(e)[:300]}) + "\n")
                        return
                    u = r.get("usage") or {}
                    totals["calls"] += 1
                    totals["input_tokens"] += u.get("input_tokens", 0)
                    out.write(json.dumps({**META, "questions_version": qv, "set": name, "id": iid, "epoch": epoch,
                                          "gold": gold, "model": r.get("model"),
                                          "noul": r["answers"]["q"]["noul"],
                                          "input_tokens": u.get("input_tokens"),
                                          "seconds": round(time.time() - t, 4)}) + "\n")
                    out.flush()

            await asyncio.gather(*(one(e, it) for e, it in jobs))
            out.close()
            print(f"{name}: {len(jobs)} calls, {time.time() - t0:.0f}s", file=sys.stderr)
    cost = totals["input_tokens"] * 0.042 / 1e6
    print(json.dumps({**totals, "estimated_cost_usd": round(cost, 4)}), file=sys.stderr)


asyncio.run(main())
