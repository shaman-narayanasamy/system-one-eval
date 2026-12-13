"""Download the medical SOMs found 2026-10-22 (bookmark: CS1 preprint, whose weights are not released)
and the base models their LoRA adapters need, at pinned revisions. No model code is run.
Gemma-4-31B-it (base of MedDecider-31B) is pulled by dl_gemma.py; it is not gated."""
import json
from huggingface_hub import snapshot_download
PINS = {
    "lion-ai/MedDecider-4B": "570b37090c37", "lion-ai/MedDecider-9B": "ec8a69da2cd9",
    "lion-ai/MedDecider-27B": "c30e18811847", "lion-ai/MedDecider-31B": "035f4543edf4",
    "lighteternal/biodecision-v2-4b": "181a2148dd6e",
    "Qwen/Qwen3.5-4B": "851bf6e806ef", "Qwen/Qwen3.5-9B": "c20223623576", "Qwen/Qwen3.8-27B": "1d4bf0f2ff60",
}
out = {}
for repo, pin in PINS.items():
    path = snapshot_download(repo, cache_dir="hf")
    sha = path.rstrip("/").rsplit("/", 1)[-1]
    assert sha.startswith(pin), (repo, sha, pin)
    out[repo] = {"revision": sha, "path": path}
    json.dump(out, open("PINS_medical.json", "w"), indent=2)
    print("DONE", repo, sha, flush=True)
print("ALL DONE", flush=True)
