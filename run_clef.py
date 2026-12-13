"""Run Cloudflare Clef or Clef-flash over every benchmark item: same items, same frozen questions.

Runs ON THE GPU SERVER, in a virtualenv with the versions the model card names, against the
snapshot pinned in ~/system-one-eval-models/PINS.json. Untested until the smoke test passes.

No format translation: the model's `systemone` function takes the hosted request body, so the
frozen Noul instructions and criteria are passed as they are to the hosted model.
Two identical passes (epochs 0 and 1) measure repeatability, as for the hosted model.

    CUDA_VISIBLE_DEVICES=0 python run_clef.py /path/to/system-one-eval clef_flash --smoke
    CUDA_VISIBLE_DEVICES=0 python run_clef.py /path/to/system-one-eval clef_flash [sets...]
"""
import json
import os
import sys
import time

import torch

EVAL, SYSTEM = sys.argv[1], sys.argv[2]
REPO = {"clef_flash": "Cloudflare/clef-flash", "clef": "Cloudflare/clef"}[SYSTEM]
sys.path.insert(0, EVAL)
import paths      # noqa: E402  (first: paths.MODELS is where the pin file lives)
PIN = json.load(open(os.path.join(paths.MODELS, "PINS.json")))[REPO]
sys.path.insert(0, PIN["path"])     # the model ships its own inference code

import datasets   # noqa: E402  (system-one-eval's loader, reads paths.DATA)
import questions  # noqa: E402
import questions2  # noqa: E402
import questions3  # noqa: E402
from joint_schema_model import load_release_model, systemone  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = tuple(int(e) for e in os.environ.get("EPOCHS", "0,1").split(","))   # passes to run now
model, processor = load_release_model(PIN["path"], device=DEVICE)
META = {"system": SYSTEM, "repo": REPO, "revision": PIN["revision"], "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "batch_size": 1}
print(json.dumps(META), file=sys.stderr)


def ask(state, q):
    t = time.time()
    r = systemone(model, processor, {"model": SYSTEM, "state": state, "questions": {
        "q": {"type": "noul", "instructions": q["instructions"], "criteria": q.get("criteria") or {}}}})
    return r["answers"]["q"]["noul"], r["usage"]["input_tokens"], round(time.time() - t, 4)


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
for name in datasets.expand(sys.argv[3:]):
    path = f"{OUT}/{name}.jsonl"
    done = {(json.loads(l)["id"], json.loads(l)["epoch"]) for l in open(path)} if os.path.exists(path) else set()
    q, qv = questions3.lookup(name)
    t0 = time.time()
    with open(path, "a") as out:
        for epoch in EPOCHS:
            for iid, state, gold in datasets.load(name):
                if (iid, epoch) in done:
                    continue
                p, n, s = ask(state, q)
                out.write(json.dumps({**META, "questions_version": qv, "set": name, "id": iid, "epoch": epoch,
                                      "gold": gold, "noul": p, "input_tokens": n, "seconds": s}) + "\n")
                out.flush()
    print(f"{name}: done in {time.time() - t0:.0f}s", file=sys.stderr)
peak = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else None
json.dump({**META, "wall_seconds": round(time.time() - t_run), "peak_gpu_gib": peak},
          open(f"{OUT}/RUN-{'-'.join(map(str, EPOCHS))}.json", "w"), indent=2)
