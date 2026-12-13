"""Second post-release paper set (`epmc2026b`, planned 2026-10-07): papers first published after
the latest system release (Decider v1.1, 2026-10-05). Same eligibility, cleaning and selection code
as fetch_epmc.py, which is imported unchanged; only the window, folder, seed and sizes differ.

    .venv/bin/python fetch_epmc_b.py candidates     # fetch and count; selects nothing
    .venv/bin/python fetch_epmc_b.py select         # seeded draw, after the plan fixes the sizes
"""
import datetime
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import fetch_epmc as F
from paths import DATA

START, END = "2026-10-06", "2026-10-10"     # plan, 2026-10-13 (the 2026-10-07 attempt used 10-06 to 10-07)
F.QUERY = F.QUERY.replace("FIRST_PDATE:[2026-09-11 TO 2026-09-30]", f"FIRST_PDATE:[{START} TO {END}]")
assert START in F.QUERY
F.OUT = OUT = os.path.join(DATA, "epmc-2026-10-r2")   # the abandoned first attempt stays in epmc-2026-10
F.SEED = 20261007
F.N_MAIN, F.N_SN = 250, 45          # planned 2026-10-07; replaced by a census in `select` (plan, 2026-10-13)



def jats_abstract(pmcid):
    """(abstract in the search API's flattened form, publication dates in the article XML).

    Europe PMC's search index carries no abstract for records this new (it arrives with the PubMed
    record a few days later), so the abstract is read from the full-text XML and its section titles
    are written as <h4> headings, the form `fetch_epmc.split` expects.
    """
    root = ET.fromstring(F.get(f"{F.API}/{pmcid}/fullTextXML"))
    abstracts = root.findall(".//front//abstract")
    plain = [a for a in abstracts if not a.get("abstract-type")] or abstracts
    parts = []
    if plain:
        a = plain[0]
        secs = a.findall("sec")
        if not secs:
            parts.append(F.text(a))
        for s in secs:
            title = F.text(s.find("title"))
            body = F.text(s)[len(title):].strip() if title else F.text(s)
            parts.append((f"<h4>{title.rstrip(':')}</h4>" if title else " ") + body)
    dates = []
    for d in root.findall(".//front//article-meta/pub-date"):
        y, m, day = d.findtext("year"), d.findtext("month"), d.findtext("day")
        if y and m and day:
            dates.append(f"{int(y):04d}-{int(m):02d}-{int(day):02d}")
    return "".join(parts), sorted(dates)


os.makedirs(OUT, exist_ok=True)
if sys.argv[1] == "candidates":
    rows = F.candidates()
    for r in rows:                      # the search index has no abstracts yet for these dates
        try:
            r["abstract"], r["jats_pub_dates"] = jats_abstract(r["pmcid"])
        except Exception as e:
            r["abstract"], r["jats_error"] = "", repr(e)[:200]
        time.sleep(0.05)
    late = [r for r in rows if r.get("jats_pub_dates") and min(r["jats_pub_dates"]) < START]
    for r in late:                      # any publication date in the article itself before the window
        r["abstract"], r["excluded_early_pub_date"] = "", min(r["jats_pub_dates"])
    with open(f"{OUT}/candidates.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if F.split(r["abstract"])]
    pool = [r for r in ok if F.SN_FIELDS.search(" ".join([r["title"] or ""] + r["keywords"] + r["mesh"]))]
    json.dump({"query": F.QUERY, "fetched": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "candidates": len(rows), "with_conclusion": len(ok), "sn_field_pool_all": len(pool), "seed": F.SEED,
               "abstract_source": "full-text XML (search index had none)", "jats_errors": sum("jats_error" in r for r in rows),
               "excluded_early_pub_date": len(late)},
              open(f"{OUT}/MANIFEST.json", "w"), indent=1)
    print(f"{len(rows)} candidates, {len(ok)} with a labelled conclusion, {len(pool)} of those in SN fields")
else:
    rows = [json.loads(l) for l in open(f"{OUT}/candidates.jsonl")]
    hits = {h["pmcid"] for h in json.load(open(f"{OUT}/preprint_title_hits.json"))}   # preprint_title_check.py, run first
    F.N_MAIN = sum(bool(F.split(r["abstract"])) and r["pmcid"] not in hits for r in rows)   # census (plan, 2026-10-13)
    F.N_SN = 0
    sel, n_ok, n_pool = F.select(rows)
    with open(f"{OUT}/selected.jsonl", "w") as f:
        for r in sel:
            f.write(json.dumps(r) + "\n")
    m = json.load(open(f"{OUT}/MANIFEST.json"))
    m.update({"with_conclusion_after_exclusions": n_ok, "sn_field_pool": n_pool, "selected": len(sel),
              "n_main": F.N_MAIN, "n_sn": F.N_SN})
    json.dump(m, open(f"{OUT}/MANIFEST.json", "w"), indent=1)
    print(f"{n_ok} eligible, {n_pool} in the SN-field pool after main; selected {len(sel)}")
