"""Run Bespoke-Nimble-9B over every benchmark item: same items, same frozen questions.

Runs ON THE GPU SERVER, inside the Nimble virtualenv, from ~/system-one-eval-nimble/nimble,
after Nimble's own setup has written .cache/nimble-model.json. Untested until then.

Format translation (not a wording change): Nimble's boolean field takes one `description`,
so the frozen Noul instructions and both criteria are joined into it verbatim. State is
serialised to JSON exactly as for the other two systems, so backticked keys still resolve.

    CUDA_VISIBLE_DEVICES=0 python run_nimble.py /path/to/system-one-eval
"""
import json
import os
import sys
import time

EVAL = sys.argv[1]
sys.path.insert(0, EVAL)
import paths      # noqa: E402  (first: paths.NIMBLE is the Nimble checkout)
NIMBLE = paths.NIMBLE
sys.path.insert(0, NIMBLE)          # the repository is not pip-installed; import from its root
os.chdir(NIMBLE)

import datasets   # noqa: E402  (system-one-eval's loader, reads paths.DATA)
import questions  # noqa: E402
import questions2  # noqa: E402
import questions3  # noqa: E402
from nimble.scoring.cuda_scorer import CudaCandidateScorer  # noqa: E402

config = json.load(open(".cache/nimble-model.json"))
scorer = CudaCandidateScorer(**config)
OUT = os.path.join(EVAL, paths.RAW, "nimble" + os.environ.get("PASS_SUFFIX", ""))   # "-pass2": identical second pass (plan, 2026-10-07)
os.makedirs(OUT, exist_ok=True)
META = {"system": "bespoke-nimble-9b", "revision": config["revision"],
        "nimble_commit": open("../NIMBLE_COMMIT").read().strip(),
        "questions_version": questions.VERSION}


def schema_for(q):
    c = q.get("criteria") or {}
    desc = f"{q['instructions']} True: {c.get('true', 'yes')}. False: {c.get('false', 'no')}."
    return {"q": {"type": "boolean", "description": desc}}


os.chdir(EVAL)
for name in datasets.expand(sys.argv[2:]):
    path = f"{OUT}/{name}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    q, qv = questions3.lookup(name)
    schema = schema_for(q)
    t0 = time.time()
    with open(path, "a") as out:
        for iid, state, gold in datasets.load(name):
            if iid in done:
                continue
            t = time.time()
            r = scorer.score(json.dumps(state, ensure_ascii=False), schema)
            scores = r["fields"]["q"]["scores"]            # candidate -> probability
            p_true = scores.get(True, scores.get("true", scores.get("True")))
            out.write(json.dumps({**META, "questions_version": qv, "set": name, "id": iid, "gold": gold,
                                  "noul": p_true, "raw_scores": {str(k): v for k, v in scores.items()},
                                  "seconds": round(time.time() - t, 4)}) + "\n")
            out.flush()
    print(f"{name}: done in {time.time() - t0:.0f}s", file=sys.stderr)
