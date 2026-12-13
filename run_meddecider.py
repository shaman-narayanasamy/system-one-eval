"""Run a MedDecider model (lion-ai) over benchmark items: same items, same frozen questions.
Post hoc, reported separately (plan entry 2026-10-22); never pooled with the eight v1 systems.

Runs ON THE GPU SERVER in venvs/meddecider, against the adapter and base-model snapshots pinned in
~/system-one-eval-models/PINS_medical.json. Untested until the smoke test passes.

Format translation (not a wording change), as for InnerJev: the model's `decide` takes a question
and a list of options, so the frozen Noul instructions are the question and the true and false
criteria are the two options, verbatim; P(yes) is the probability of the first option. Both option
orders are averaged and the shipped temperature applied, as the shipped code does by default. The
state is serialised with json.dumps by the shipped code. Two identical passes measure repeatability.

    CUDA_VISIBLE_DEVICES=2 python run_meddecider.py /path/to/system-one-eval meddecider_9b --smoke
    CUDA_VISIBLE_DEVICES=2 python run_meddecider.py /path/to/system-one-eval meddecider_9b [sets...]
"""
import json
import os
import sys
import time

import torch

EVAL, SYSTEM = sys.argv[1], sys.argv[2]
REPO, BASE = {"meddecider_4b": ("lion-ai/MedDecider-4B", "Qwen/Qwen3.5-4B"),
              "meddecider_9b": ("lion-ai/MedDecider-9B", "Qwen/Qwen3.5-9B"),
              "meddecider_27b": ("lion-ai/MedDecider-27B", "Qwen/Qwen3.8-27B"),
              "meddecider_31b": ("lion-ai/MedDecider-31B", "google/gemma-4-31B-it")}[SYSTEM]
sys.path.insert(0, EVAL)
import paths      # noqa: E402  (first: paths.MODELS is where the pin file lives)
PINS = json.load(open(os.path.join(paths.MODELS, "PINS_medical.json")))
PIN, BASE_PIN = PINS[REPO], PINS[BASE]
sys.path.insert(0, PIN["path"])     # the model ships its own inference code

import datasets   # noqa: E402
import questions3  # noqa: E402
from meddecider_infer import MedDecider  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = tuple(int(e) for e in os.environ.get("EPOCHS", "0,1").split(","))
model = MedDecider(PIN["path"], base=BASE_PIN["path"], device=DEVICE)
META = {"system": SYSTEM, "repo": REPO, "revision": PIN["revision"], "base": BASE,
        "base_revision": BASE_PIN["revision"], "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "batch_size": 1}
print(json.dumps(META), file=sys.stderr)


def ask(state, q):
    c = q.get("criteria") or {}
    options = [c.get("true", "yes"), c.get("false", "no")]
    t = time.time()
    probs = model.decide(state, q["instructions"], options, qtype="noul")
    s = round(time.time() - t, 4)
    n = len(model.tok(model.prompt(state, q["instructions"], options), add_special_tokens=False)["input_ids"])
    return probs[options[0]], n, s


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
