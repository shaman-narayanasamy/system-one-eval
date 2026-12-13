"""Run Fastino GLiNER2.5-Decide (340M) over every benchmark item: same items, same frozen questions.

Runs ON THE GPU SERVER, in a virtualenv with the `gliner2` package, against the snapshot pinned in
~/system-one-eval-models/PINS.json. Untested until the smoke test passes.

Format translation (not a wording change): the frozen instructions are the `prompt`; the labels are
`yes` and `no`, each carrying the frozen criterion as its description. State is serialised to JSON
exactly as for Nimble. The model is called in its single-label mode, where the returned confidence
is a softmax over the two labels, so P(yes) = confidence if the label is `yes`, else 1 - confidence.
The model card warns that its scores need not be probabilities; calibration carries that caveat.
Two identical passes (epochs 0 and 1) measure repeatability, as for the hosted model.

    CUDA_VISIBLE_DEVICES=0 python run_gliner.py /path/to/system-one-eval --smoke
    CUDA_VISIBLE_DEVICES=0 python run_gliner.py /path/to/system-one-eval [sets...]
"""
import importlib.metadata as md
import json
import os
import sys
import time

import torch

EVAL, SYSTEM, REPO = sys.argv[1], "gliner_decide", "fastino/GLiNER2.5-Decide"
sys.path.insert(0, EVAL)
import paths      # noqa: E402  (first: paths.MODELS is where the pin file lives)
PIN = json.load(open(os.path.join(paths.MODELS, "PINS.json")))[REPO]

import datasets   # noqa: E402  (system-one-eval's loader, reads paths.DATA)
import questions  # noqa: E402
import questions2  # noqa: E402
import questions3  # noqa: E402
from gliner2 import AutoExtractor  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = tuple(int(e) for e in os.environ.get("EPOCHS", "0,1").split(","))   # passes to run now
model = AutoExtractor.from_pretrained(PIN["path"]).to(DEVICE)
tokenizer = AutoTokenizer.from_pretrained(PIN["path"])   # only to count state tokens
META = {"system": SYSTEM, "repo": REPO, "revision": PIN["revision"], "torch": torch.__version__,
        "package": md.version("gliner2"), "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "batch_size": 1}
print(json.dumps(META), file=sys.stderr)


def ask(state, q):
    c = q.get("criteria") or {}
    text = json.dumps(state, ensure_ascii=False)
    task = {"q": {"labels": {"yes": c.get("true", "yes"), "no": c.get("false", "no")}, "prompt": q["instructions"]}}
    t = time.time()
    a = model.classify_text(text, task, include_confidence=True)["q"]
    s = round(time.time() - t, 4)
    p = a["confidence"] if a["label"] == "yes" else 1 - a["confidence"]
    return p, len(tokenizer(text)["input_ids"]), s      # state tokens; the prompt and labels come on top


if "--smoke" in sys.argv:   # made-up items, in no set; checks the interface, not the model
    for text, expect in [("The invoice was paid in full on 3 March.", True),
                         ("The invoice is still unpaid and now overdue.", False)]:
        p, n, s = ask({"note": text}, {"instructions": "Has the invoice been paid?",
                                       "criteria": {"true": "It was paid.", "false": "It was not paid."}})
        print(json.dumps({"state": text, "noul": p, "state_tokens": n, "seconds": s,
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
                p, n, s = ask(state, q)
                out.write(json.dumps({**META, "questions_version": qv, "set": name, "id": iid, "epoch": epoch,
                                      "gold": gold, "noul": p, "state_tokens": n, "seconds": s}) + "\n")
                out.flush()
    print(f"{name}: done in {time.time() - t0:.0f}s", file=sys.stderr)
peak = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else None
json.dump({**META, "wall_seconds": round(time.time() - t_run), "peak_gpu_gib": peak},
          open(f"{OUT}/RUN-{'-'.join(map(str, EPOCHS))}.json", "w"), indent=2)
