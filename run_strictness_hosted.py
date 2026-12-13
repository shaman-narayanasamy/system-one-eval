"""Hosted Jev over all 32,919 eligibility criteria, identical question to the 2026-09-21 local run.

Differences from that run, both deliberate: the hosted model, and the full criterion text
(the original sent 400 characters). Row i here is row i of kb-management/.ctg-cache/strictness.json.
Resumes from existing rows.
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

from typesafe_sdk import AsyncTypeSafeClient, Choice

import paths
import strictness_jobs as S

MODEL = "jev-1.13.0"
OUT = f"{paths.RAW}/jev/strictness.jsonl"
q = S.QUESTION["strictness"]
QUESTION = {"s": Choice(instructions=q["instructions"], criteria={o: None for o in q["criteria"]})}


async def main():
    jobs = S.jobs()
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["row"] for l in open(OUT)}
    todo = [(i, j) for i, j in enumerate(jobs) if i not in done]
    print(f"{len(todo)} to run ({len(done)} already done)", file=sys.stderr)
    sem = asyncio.Semaphore(8)
    tok, errs, t0 = [0], [0], time.time()
    out = open(OUT, "a")
    async with AsyncTypeSafeClient(model=MODEL) as client:
        async def one(i, j):
            async with sem:
                try:
                    r = (await client.system_one(state=j["text"], questions=QUESTION)).model_dump()
                except Exception as e:
                    errs[0] += 1
                    out.write(json.dumps({"row": i, **j, "error": repr(e)[:300]}) + "\n")
                    return
                a = r["answers"]["s"]
                tok[0] += (r.get("usage") or {}).get("input_tokens", 0)
                out.write(json.dumps({"row": i, "year": j["year"], "topic": j["topic"], "nct": j["nct"],
                                      "chars": len(j["text"]), "model": r.get("model"),
                                      "label": a["choice"], "probabilities": a["probabilities"],
                                      "confidence": a["confidence"]}) + "\n")
                out.flush()
                n = i + 1
                if n % 2000 == 0:
                    print(f"  row {n}  {time.time()-t0:.0f}s  ${tok[0]*0.042/1e6:.3f}", file=sys.stderr)
        await asyncio.gather(*(one(i, j) for i, j in todo))
    out.close()
    print(json.dumps({"calls": len(todo) - errs[0], "errors": errs[0], "input_tokens": tok[0],
                      "estimated_cost_usd": round(tok[0] * 0.042 / 1e6, 3),
                      "minutes": round((time.time() - t0) / 60, 1)}), file=sys.stderr)


asyncio.run(main())
