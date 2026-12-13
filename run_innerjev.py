"""Run InnerJev-27B-Full over every benchmark item: same items, same frozen questions.

Runs ON THE GPU SERVER, in a virtualenv with the InnerJev package installed from its repository
(~/system-one-eval-models/InnerJev, commit recorded per row), against the snapshot pinned in
~/system-one-eval-models/PINS.json. BF16, one GPU, batch size 1. Untested until the smoke test passes.

Format translation (not a wording change): InnerJev's Noul row takes a `question` and two options,
`yes` and `no`, each with a description. The frozen instructions are the question; the frozen true
and false criteria are the two descriptions, verbatim. State is serialised to JSON exactly as for
Nimble. Inputs over the package's 6,000-token default raise; they are recorded as errors.
Two identical passes (epochs 0 and 1) measure repeatability, as for the hosted model.

    CUDA_VISIBLE_DEVICES=0 python run_innerjev.py /path/to/system-one-eval --smoke
    CUDA_VISIBLE_DEVICES=0 python run_innerjev.py /path/to/system-one-eval [sets...]
"""
import json
import os
import subprocess
import sys
import time

import torch

EVAL, SYSTEM, REPO = sys.argv[1], "innerjev", "jylin001206/InnerJev-27B-Full"
sys.path.insert(0, EVAL)
import paths      # noqa: E402  (first: paths.MODELS is where the pin file lives)
ROOT = paths.MODELS
PIN = json.load(open(f"{ROOT}/PINS.json"))[REPO]

import datasets   # noqa: E402  (system-one-eval's loader, reads paths.DATA)
import questions  # noqa: E402
import questions2  # noqa: E402
import questions3  # noqa: E402
from innerjev.infer import DecisionEngine  # noqa: E402

CPU = not torch.cuda.is_available()
EPOCHS = tuple(int(e) for e in os.environ.get("EPOCHS", "0,1").split(","))   # passes to run now
engine = DecisionEngine(PIN["path"], precision="bf16", gpus=1, gpu_index=0, cpu=CPU)
META = {"system": SYSTEM, "repo": REPO, "revision": PIN["revision"], "torch": torch.__version__,
        "innerjev_commit": subprocess.check_output(["git", "-C", f"{ROOT}/InnerJev", "rev-parse", "HEAD"], text=True).strip(),
        "device": "cpu" if CPU else torch.cuda.get_device_name(0), "batch_size": 1, "precision": "bf16"}
print(json.dumps(META), file=sys.stderr)


def ask(state, q):
    c = q.get("criteria") or {}
    row = {"id": "q", "type": "noul", "state": json.dumps(state, ensure_ascii=False), "question": q["instructions"],
           "options": [{"key": "yes", "desc": c.get("true", "yes")}, {"key": "no", "desc": c.get("false", "no")}]}
    t = time.time()
    r = engine.predict([row])[0]
    return r["noul"], r["input_tokens"], round(time.time() - t, 4)


if "--smoke" in sys.argv:   # made-up items, in no set; checks the interface, not the model
    for text, expect in [("The invoice was paid in full on 3 March.", True),
                         ("The invoice is still unpaid and now overdue.", False)]:
        p, n, s = ask({"note": text}, {"instructions": "Has the invoice been paid?",
                                       "criteria": {"true": "It was paid.", "false": "It was not paid."}})
        print(json.dumps({"state": text, "noul": p, "input_tokens": n, "seconds": s,
                          "as_expected": (p > 0.5) == expect}))
    sys.exit(0)

OUT = os.path.join(EVAL, paths.RAW, SYSTEM)
os.makedirs(OUT, exist_ok=True)
os.chdir(EVAL)
t_run = time.time()
for name in datasets.expand(sys.argv[2:]):
    path = f"{OUT}/{name}.jsonl"
    done = {(json.loads(l)["id"], json.loads(l)["epoch"]) for l in open(path)} if os.path.exists(path) else set()
    q, qv = questions3.lookup(name)
    t0 = time.time()
    with open(path, "a") as out:
        for epoch in EPOCHS:
            for iid, state, gold in datasets.load(name):
                if (iid, epoch) in done:
                    continue
                base = {**META, "questions_version": qv, "set": name, "id": iid, "epoch": epoch, "gold": gold}
                try:
                    p, n, s = ask(state, q)
                except ValueError as e:      # over-length input: recorded, never silently dropped
                    out.write(json.dumps({**base, "error": repr(e)[:300]}) + "\n")
                    continue
                out.write(json.dumps({**base, "noul": p, "input_tokens": n, "seconds": s}) + "\n")
                out.flush()
    print(f"{name}: done in {time.time() - t0:.0f}s", file=sys.stderr)
peak = None if CPU else torch.cuda.max_memory_allocated() / 2**30
json.dump({**META, "wall_seconds": round(time.time() - t_run), "peak_gpu_gib": peak},
          open(f"{OUT}/RUN-{'-'.join(map(str, EPOCHS))}.json", "w"), indent=2)
