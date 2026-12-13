"""Post-release papers from Europe PMC (question version 3 set, planned 2026-09-30).

Eligible: first published 2026-09-11 to 2026-09-30, peer-reviewed research article, open access
with full text, CC BY or CC0, no linked preprint (Europe PMC HAS_PREPRINT), not itself a preprint,
and a structured abstract with a labelled conclusion (so the answer can be removed mechanically).
Writes every record with its abstract to candidates.jsonl, then two seeded draws among those with a
conclusion section: `main` (N_MAIN at random) and `sn_fields` (N_SN from microbiome, metagenomics
and phage papers not already in `main`), to <data root>/data/epmc-2026-09/selected.jsonl.

    .venv/bin/python fetch_epmc.py
"""
import datetime
import html
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from paths import DATA

QUERY = ('FIRST_PDATE:[2026-09-11 TO 2026-09-30] AND NOT SRC:PPR AND OPEN_ACCESS:y AND HAS_FT:y '
         'AND (LICENSE:"cc by" OR LICENSE:"cc0") AND NOT HAS_PREPRINT:y AND PUB_TYPE:"research-article"')
SAMPLE, SEED = 600, 20260930          # first-pass full-text draw (kept for a later full-text extension)
N_MAIN, N_SN = 400, 50
SN_FIELDS = re.compile(r"microbiom|metagenom|microbiota|16S rRNA|bacteriophage|\bphage|gut bacteria|"
                       r"microbial communit|metatranscriptom|shotgun sequencing|microbiolog|bacteria|"
                       r"antimicrobial resistance|antibiotic resistance|whole.genome sequencing|bioinformatic", re.I)
# the conclusion heading as Europe PMC flattens structured abstracts ("...ResultsX...ConclusionsY")
CONCLUSION = re.compile(r"(?:Conclusions?|Interpretation|Significance)(?=\s*[:A-Z])")
# only real markup: a bare "<" in "p < 0.05" is text (fixed 2026-09-30; see plan Deviations)
TAGS = re.compile(r"</?(?:b|i|sub|sup|h\d?|p|br|em|strong|u)\b[^<>]*>", re.I)
OUT = os.path.join(DATA, "epmc-2026-09")
API = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(url)


def candidates():
    rows, cursor = [], "*"
    while True:
        q = urllib.parse.urlencode({"query": QUERY, "format": "json", "pageSize": 1000,
                                    "resultType": "core", "cursorMark": cursor})
        d = json.loads(get(f"{API}/search?{q}"))
        for r in d["resultList"]["result"]:
            rows.append({"pmcid": r.get("pmcid"), "pmid": r.get("pmid"), "doi": r.get("doi"),
                         "title": r.get("title"), "journal": (r.get("journalInfo") or {}).get("journal", {}).get("title"),
                         "first_pdate": r.get("firstPublicationDate"), "license": r.get("license"),
                         "mesh": [m.get("descriptorName") for m in (r.get("meshHeadingList") or {}).get("meshHeading", [])],
                         "keywords": (r.get("keywordList") or {}).get("keyword", []),
                         "abstract": r.get("abstractText") or ""})
        nxt = d.get("nextCursorMark")
        if not nxt or nxt == cursor or not d["resultList"]["result"]:
            return [r for r in rows if r["pmcid"]]
        cursor = nxt


def text(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def fulltext(pmcid):
    root = ET.fromstring(get(f"{API}/{pmcid}/fullTextXML"))
    abstract = text(root.find(".//abstract"))
    secs = [{"title": text(s.find("title")), "text": text(s)} for s in root.findall(".//body/sec")]
    return {"abstract": abstract, "sections": secs}


def split(abstract):
    """(abstract without its conclusion, conclusion) or None when there is no labelled conclusion."""
    a = html.unescape(TAGS.sub("", abstract))
    m = list(CONCLUSION.finditer(a))
    if not m or m[-1].start() < 0.4 * len(a):
        return None
    cut = m[-1]
    return a[:cut.start()].strip(), a[cut.end():].strip(" :")


def select(rows):
    excluded = set()
    if os.path.exists(f"{OUT}/preprint_title_hits.json"):   # preprints Europe PMC did not link, found by title
        excluded = {h["pmcid"] for h in json.load(open(f"{OUT}/preprint_title_hits.json"))}
    ok = [r for r in sorted(rows, key=lambda r: r["pmcid"]) if split(r["abstract"]) and r["pmcid"] not in excluded]
    rng = random.Random(SEED)
    main_ = rng.sample(ok, N_MAIN)
    taken = {r["pmcid"] for r in main_}
    pool = [r for r in ok if r["pmcid"] not in taken
            and SN_FIELDS.search(" ".join([r["title"] or ""] + r["keywords"] + r["mesh"]))]
    sn = rng.sample(pool, min(N_SN, len(pool)))
    out = []
    for stratum, R in (("main", main_), ("sn_fields", sn)):
        for r in R:
            state, conclusion = split(r["abstract"])
            out.append({**r, "stratum": stratum, "abstract_without_conclusion": state, "conclusion": conclusion})
    return out, len(ok), len(pool)


def main():
    os.makedirs(OUT, exist_ok=True)
    fetched = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    rows = candidates()
    with open(f"{OUT}/candidates.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sel, n_ok, n_pool = select(rows)
    with open(f"{OUT}/selected.jsonl", "w") as f:
        for r in sel:
            f.write(json.dumps(r) + "\n")
    if os.path.exists(f"{OUT}/sample.jsonl"):          # first-pass full-text draw already on disk
        json.dump({"query": QUERY, "fetched": fetched, "candidates": len(rows), "with_conclusion": n_ok,
                   "sn_field_pool": n_pool, "selected": len(sel), "seed": SEED},
                  open(f"{OUT}/MANIFEST.json", "w"), indent=1)
        print(f"{len(rows)} candidates, {n_ok} with a labelled conclusion, {n_pool} in SN fields; selected {len(sel)}")
        return
    pick = random.Random(SEED).sample(sorted(rows, key=lambda r: r["pmcid"]), min(SAMPLE, len(rows)))
    n_ok = 0
    with open(f"{OUT}/sample.jsonl", "w") as f:
        for r in pick:
            try:
                r = {**r, **fulltext(r["pmcid"])}
                n_ok += bool(r["sections"])
            except Exception as e:
                r = {**r, "error": repr(e)[:200]}
            f.write(json.dumps(r) + "\n")
            time.sleep(0.1)
    json.dump({"query": QUERY, "fetched": fetched, "candidates": len(rows), "sample": len(pick),
               "sample_with_body": n_ok, "seed": SEED}, open(f"{OUT}/MANIFEST.json", "w"), indent=1)
    print(f"{len(rows)} candidates, {len(pick)} sampled, {n_ok} with full-text sections -> {OUT}")


if __name__ == "__main__":
    main()
