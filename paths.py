"""Where inputs and outputs live. Code stays in this repository; data does not have to.

Set SYSTEM_ONE_EVAL_DATA (environment or .env) to a directory holding `data/` (benchmarks),
`results/raw/` (model outputs) and `results/annotations/` (human marks). Unset, all three resolve
inside the working directory, as in the README. Reports and tables are written to `results/` and
`supplementary/` here; they are rebuilt by the code and not tracked in git.

Three more locations sit outside the repository and differ per machine: MODELS, NIMBLE and
SHEET below. Each can be set the same way (environment or .env); unset, each keeps the value
used for the published runs.
"""
import os

_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
ROOT = os.environ.get("SYSTEM_ONE_EVAL_DATA", "")
if not ROOT and os.path.exists(_ENV):
    for line in open(_ENV):
        k, _, v = line.strip().partition("=")
        if k == "SYSTEM_ONE_EVAL_DATA" and v:
            ROOT = v.strip().strip('"').strip("'")
ROOT = os.path.expanduser(ROOT) if ROOT else "."

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(ROOT, "results", "raw")
ANN = os.path.join(ROOT, "results", "annotations")


def _setting(key, default):
    """Environment first, then .env, then the default."""
    value = os.environ.get(key, "")
    if not value and os.path.exists(_ENV):
        for line in open(_ENV):
            k, _, v = line.strip().partition("=")
            if k == key and v:
                value = v.strip().strip('"').strip("'")
    return os.path.expanduser(value or default)


# GPU server: model snapshots, virtualenvs and PINS*.json (models/MODELS.md, models/build_env*.sh)
MODELS = _setting("SYSTEM_ONE_EVAL_MODELS", "~/system-one-eval-models")
# GPU server: checkout of the Nimble repository (run_nimble.py)
NIMBLE = _setting("SYSTEM_ONE_EVAL_NIMBLE", "~/system-one-eval-nimble/nimble")
# the marked 74-item validation sheet (compare_sheet.py)
SHEET = _setting("SYSTEM_ONE_EVAL_SHEET", "~/Desktop/validation-sheet.txt")
