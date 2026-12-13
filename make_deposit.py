"""Builds the public data deposit from the data root: raw model outputs and the article sets.

The deposit is what the repository cannot rebuild without a GPU, an API key or a live source:
every raw output row, the post-release article sets (selection and items), the human marks on
their answer key and the openFDA file as fetched. Third-party benchmark files are left out (their
licences differ; `DATA.md` says how to fetch them), and so is anything holding their text. Unpacked, the folder is a data root:
point SYSTEM_ONE_EVAL_DATA at it.

    .venv/bin/python make_deposit.py /path/to/system-one-eval-data

Copies, never moves. Writes the folder, MANIFEST.tsv (path, bytes, sha256) inside it and
`<folder>.zip` beside it. Refuses to write into a folder that already exists.
"""
import glob
import hashlib
import os
import shutil
import sys
import zipfile

from paths import ANN, DATA, RAW

# Raw outputs: every system folder. Left out: the eligibility strand (not part of this study).
RAW_SKIP = {"jev/strictness.jsonl"}

# Data: listed one by one, so nothing reaches the deposit by accident.
DATA_FILES = [
    "MANIFEST.json", "MANIFEST.v1.json",          # source, split, revision and counts of every benchmark file
    "openfda-enforcement-2026.jsonl",             # live API: the fetched file is the data set (public domain)
    "epmc-2026-09/MANIFEST.json", "epmc-2026-09/candidates.jsonl", "epmc-2026-09/selected.jsonl",
    "epmc-2026-09/preprint_title_hits.json", "epmc-2026-09/jats_dates_check.json",
    "epmc-2026-09/items.jsonl",
    "epmc-2026-09/MANIFEST-topup.json", "epmc-2026-09/topup-order.jsonl",
    "epmc-2026-09/items-topup.jsonl", "epmc-2026-09/items-topup-skips.jsonl",
    "epmc-2026-10-r2/MANIFEST.json", "epmc-2026-10-r2/candidates.jsonl", "epmc-2026-10-r2/selected.jsonl",
    "epmc-2026-10-r2/preprint_title_hits.json", "epmc-2026-10-r2/preprint_title_near.json",
    "epmc-2026-10-r2/items.jsonl",
]
# Human marks on the article answer key (human_checked_subset.py). The model second rater of the
# eligibility strand (claude-annotator.json) is not part of this study and stays out.
ANN_FILES = ["epmc-check-marks.jsonl", "epmc-check-marks-topup.jsonl", "epmc-check-marks-second.jsonl",
             "epmc-check-rulings.jsonl"]
# Item files frozen with a checksum in plan/analysis-plan.md; the build stops if one has changed.
FROZEN = {
    "epmc-2026-09/items.jsonl": "3c0d51134dfd333b5aa612099923b2da85d0bd593449aa9213175223ab28c775",
    "epmc-2026-09/items-topup.jsonl": "7caf6136ac2a936d65d27fbf7a175a36ee064f339f227874bca6a8aacb9aa84a",
    "epmc-2026-10-r2/items.jsonl": "fd26c24b7da577ce50e84da1f02484e7a39358d996934b2ccab58538d3237093",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(out):
    out = os.path.abspath(os.path.expanduser(out))
    if os.path.exists(out) or os.path.exists(out + ".zip"):
        sys.exit(f"{out} or its .zip already exists; give a new path")
    pairs = [(f"{DATA}/{f}", f"data/{f}") for f in DATA_FILES]
    for folder in sorted(os.listdir(RAW)):
        for src in sorted(glob.glob(f"{RAW}/{folder}/*")):
            rel = f"{folder}/{os.path.basename(src)}"
            if os.path.isfile(src) and rel not in RAW_SKIP:
                pairs.append((src, f"results/raw/{rel}"))
    pairs += [(os.path.join(ANN, f), f"results/annotations/{f}") for f in ANN_FILES]
    for f, want in FROZEN.items():
        if sha256(f"{DATA}/{f}") != want:
            sys.exit(f"{f} does not match the checksum frozen in the plan")
    here = os.path.dirname(os.path.abspath(__file__))
    pairs.append((os.path.join(here, "DEPOSIT.md"), "README.md"))

    rows = []
    for src, rel in pairs:
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        rows.append((rel, os.path.getsize(dst), sha256(dst)))
    rows.sort()
    with open(os.path.join(out, "MANIFEST.tsv"), "w") as f:
        f.write("path\tbytes\tsha256\n" + "".join(f"{p}\t{n}\t{h}\n" for p, n, h in rows))

    with zipfile.ZipFile(out + ".zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in ["MANIFEST.tsv"] + [r[0] for r in rows]:
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))   # fixed: same input, same zip
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            with open(os.path.join(out, rel), "rb") as f:
                z.writestr(info, f.read())
    total = sum(n for _, n, _ in rows)
    print(f"{len(rows)} files, {total / 1e6:.1f} MB in {out}")
    print(f"zip: {os.path.getsize(out + '.zip') / 1e6:.1f} MB, sha256 {sha256(out + '.zip')}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
