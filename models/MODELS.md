# Model inventory — what was run, and how to get it back

Written 2026-10-26, ahead of freeing disk on `gpu-server`. Until now the pins lived only in two
JSON files on that server's home directory, which is not backed up. They are now in this repo as
`PINS_round1.json` and `PINS_medical.json`, with the download scripts beside them.

Every entry is a public Hugging Face repository pinned to an exact commit. Re-downloading a pinned
revision reproduces byte-identical weights, so the local copies on `gpu-server` are a cache, not
the only copy.

## The 14 weight sets

| # | Repository | Revision (HF commit) | Size | Role |
|---|---|---|---|---|
| 1 | `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | 59 GB | comparator |
| 2 | `Cloudflare/clef` | `2f3de3dd85f379784083b0814d997ab627200f0c` | 52 GB | comparator |
| 3 | `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | 52 GB | **base, needed for checklist gap B1** |
| 4 | `jylin001206/InnerJev-27B-Full` | `3f229c41d97e68c792aa0ebfce35e047db3a823e` | 51 GB | comparator |
| 5 | `perplexity-ai/pplx-decider-v1.1-27b` | `3b45dead91dfa6d95aad6b95764a606fab2bf7a6` | 49 GB | comparator |
| 6 | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 19 GB | **base, B1** |
| 7 | `Cloudflare/clef-flash` | `17f0b0ad64efb65d273590632833508766b2aae6` | 18 GB | comparator |
| 8 | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 8.8 GB | **base, B1** |
| 9 | `lighteternal/biodecision-v2-4b` | `181a2148dd6e8b815f220b2a090c27b6f69b4b9c` | 8.8 GB | comparator |
| 10 | `fastino/GLiNER2.5-Decide` | `5a7adf72a23b4d311abae6ce050d7f0012bb3416` | 1.9 GB | comparator |
| 11 | `lion-ai/MedDecider-31B` | `035f4543edf46202347515cda8201f1457b1d5fb` | 256 MB | LoRA adapter |
| 12 | `lion-ai/MedDecider-27B` | `c30e188118471138300c79f2f963cbdac530e658` | 223 MB | LoRA adapter |
| 13 | `lion-ai/MedDecider-9B` | `ec8a69da2cd96b2ddd2ff4e314ba9a40b71936c3` | 166 MB | LoRA adapter |
| 14 | `lion-ai/MedDecider-4B` | `570b37090c379ad722186a79a3432a31be463fc9` | 124 MB | LoRA adapter |

Total on disk: 363 GB including the six virtual environments below.

The four MedDecider entries are adapters only. They are useless without their base models, which
are the Qwen entries above, so those three bases carry double duty: the B1 log-probability
baseline and the medical adapters.

## How to pull any of them back

```
python models/dl_models.py    # round 1: clef, clef-flash, pplx-decider, InnerJev
python models/dl_medical.py   # medical batch + Qwen bases
python models/dl_gemma.py     # gemma-4-31B-it
```

Each script calls `snapshot_download` and asserts the returned commit matches the pin, so a
silently moved upstream tag fails loudly instead of producing different weights. No model code is
executed during download.

## Serving stack per environment

Reproduction needs the runtime too. These are the six virtual environments as they stood:

| Environment | Stack |
|---|---|
| biodecision | torch 2.13.0+cu129, transformers 5.19.0, vllm 0.32.0+cu129, flashinfer 0.7.0.post1 |
| clef | torch 2.11.0+cu128, transformers 5.10.2, accelerate 1.15.0, flash-linear-attention 0.5.2 |
| decider | torch 2.14.0+cu126, transformers 5.17.0, accelerate 1.15.0 |
| gliner | torch 2.8.0+cu128, transformers 5.19.0, gliner2 2.0.0, peft 0.21.2 |
| innerjev | torch 2.8.0+cu128, transformers 5.14.1, accelerate 1.10.1, peft 0.21.0 |
| meddecider | torch 2.8.0+cu128, transformers 5.20.2, peft 0.21.2 |

The repository's own `requirements.lock.txt` covers the analysis side.

## Honest caveats on recoverability

Pinning a commit guarantees identical weights **if the upstream repository still serves that
commit**. Three ways that can fail, none of them hypothetical in this field:

1. **The repository is withdrawn or made private.** Small lab uploads disappear. `lion-ai`,
   `lighteternal`, `fastino` and `jylin001206` are the exposed ones here; the Cloudflare, Google,
   Qwen and Perplexity repositories are far more durable.
2. **The licence changes to gated access.** The download then needs an accepted agreement and a
   token. Gemma already ships under a custom licence; it was not gated at pull time.
3. **A commit is garbage-collected after a force-push.** Rare on Hugging Face, but the pin becomes
   unresolvable rather than wrong, which is the better failure.

So: recoverable, with high confidence for the large vendor repositories and meaningfully less for
the four small-lab ones. Nothing here is irreplaceable in the sense that the paper's numbers
depend on it, because every result is already written to `results/factsheet.md`. What would be
lost in a bad case is the ability to rerun a comparator, not the ability to report it.

If any of the four small-lab weight sets matters enough to guarantee, the answer is a copy on
Isilon, not a copy on the GPU server, whose login notice says backups are not enabled.
