"""Download the four systems added on 2026-10-07 at their pinned revisions. No model code is run."""
import json, sys
from huggingface_hub import snapshot_download
PINS = {"Cloudflare/clef-flash": "17f0b0ad64ef", "Cloudflare/clef": "2f3de3dd85f3",
        "perplexity-ai/pplx-decider-v1.1-27b": "3b45dead91df", "jylin001206/InnerJev-27B-Full": "3f229c41d97e"}
out = {}
for repo, pin in PINS.items():
    path = snapshot_download(repo, cache_dir="hf")
    sha = path.rstrip("/").rsplit("/", 1)[-1]
    assert sha.startswith(pin), (repo, sha, pin)
    out[repo] = {"revision": sha, "path": path}
    print("DONE", repo, sha, flush=True)
json.dump(out, open("PINS.json", "w"), indent=2)
print("ALL DONE", flush=True)
