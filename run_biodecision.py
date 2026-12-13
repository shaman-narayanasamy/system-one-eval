"""Run BioDecision-4B v2 (lighteternal) over benchmark items: same items, same frozen questions.
Post hoc, reported separately (plan entry 2026-10-22); never pooled with the eight v1 systems.

Runs ON THE GPU SERVER in venvs/biodecision (vLLM), against the snapshot pinned in
~/system-one-eval-models/PINS_medical.json. Untested until the smoke test passes.

No format translation: the shipped `Decider.decide` takes the hosted request's questions object,
so the frozen Noul instructions and criteria are passed as they are to the hosted model, with
`consistency` off as served and the shipped temperature. Two identical passes measure repeatability.

    CUDA_VISIBLE_DEVICES=2 python run_biodecision.py /path/to/system-one-eval --smoke
    CUDA_VISIBLE_DEVICES=2 python run_biodecision.py /path/to/system-one-eval [sets...]
"""
import json
import os
import sys
import time

EVAL, SYSTEM = sys.argv[1], "biodecision_4b"
REPO = "lighteternal/biodecision-v2-4b"
sys.path.insert(0, EVAL)
import paths       # noqa: E402  (first: paths.MODELS is where the pin file lives)
PIN = json.load(open(os.path.join(paths.MODELS, "PINS_medical.json")))[REPO]
sys.path.insert(0, PIN["path"])

import torch       # noqa: E402
import datasets    # noqa: E402
import questions3  # noqa: E402
from biodecision_server import Decider  # noqa: E402

model = None


def ask(state, q):
    t = time.time()
    r = model.decide(state, {"q": {"type": "noul", "instructions": q["instructions"],
                                   "criteria": q.get("criteria") or {}}})
    return r["answers"]["q"]["noul"], r["usage"]["input_tokens"], round(time.time() - t, 4)


def main():
    global model
    EPOCHS = tuple(int(e) for e in os.environ.get("EPOCHS", "0,1").split(","))
    model = Decider(PIN["path"], gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.5")), max_model_len=16384)
    META = {"system": SYSTEM, "repo": REPO, "revision": PIN["revision"], "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "batch_size": 1, "temperature": model.temperature}
    print(json.dumps(META), file=sys.stderr)

    if "--smoke" in sys.argv:
        for text, expect in [("The invoice was paid in full on 3 March.", True),
                             ("The invoice is still unpaid and now overdue.", False)]:
            p, n, s = ask({"note": text}, {"instructions": "Has the invoice been paid?",
                                           "criteria": {"true": "It was paid.", "false": "It was not paid."}})
            print(json.dumps({"state": text, "noul": p, "input_tokens": n, "seconds": s,
                              "as_expected": (p > 0.5) == expect}))
        return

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
                                          "gold": gold, "noul": p, "input_tokens": n, "seconds": s}) + "\n")
                    out.flush()
        print(f"{name}: done in {time.time() - t0:.0f}s", file=sys.stderr)
    json.dump({**META, "wall_seconds": round(time.time() - t_run)},
              open(f"{OUT}/RUN-{'-'.join(map(str, EPOCHS))}.json", "w"), indent=2)


if __name__ == "__main__":   # vLLM spawns worker processes; the module must be import-safe
    main()
