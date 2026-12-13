"""Base model of lion-ai/MedDecider-31B (its adapter_config says google/gemma-4-31b-it; the repo is
google/gemma-4-31B-it, Apache-2.0, not gated). Pinned; appended to PINS_medical.json. No model code is run."""
import json
from huggingface_hub import snapshot_download
repo, pin = "google/gemma-4-31B-it", "842da3794eaa"
path = snapshot_download(repo, cache_dir="hf")
sha = path.rstrip("/").rsplit("/", 1)[-1]
assert sha.startswith(pin), (sha, pin)
d = json.load(open("PINS_medical.json")); d[repo] = {"revision": sha, "path": path}
json.dump(d, open("PINS_medical.json", "w"), indent=2)
print("DONE", repo, sha, flush=True)
