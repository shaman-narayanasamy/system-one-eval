"""Preprint check by title for a paper set (plan, 2026-10-13): Europe PMC links some preprints to
their published version (`HAS_PREPRINT`, used at fetch time) but not all. Each eligible paper's
title is searched among indexed preprints; a match at similarity >= 0.85 excludes the paper.

    .venv/bin/python preprint_title_check.py epmc-2026-10-r2
"""
import difflib
import json
import re
import sys
import time
import urllib.parse

import fetch_epmc as F
from paths import DATA

MATCH, NEAR = 0.85, 0.70
OUT = f"{DATA}/{sys.argv[1]}"


def norm(t):
    return re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower()).split()


def main():
    rows = [json.loads(l) for l in open(f"{OUT}/candidates.jsonl")]
    ok = [r for r in sorted(rows, key=lambda r: r["pmcid"]) if F.split(r["abstract"])]
    hits, near = [], []
    for r in ok:
        words = norm(r["title"])
        query = "SRC:PPR AND TITLE:(" + " AND ".join(w for w in words if len(w) > 3)[:900] + ")"
        q = urllib.parse.urlencode({"query": query, "format": "json", "pageSize": 25, "resultType": "lite"})
        res = json.loads(F.get(f"{F.API}/search?{q}"))["resultList"]["result"]
        best = max(((difflib.SequenceMatcher(None, " ".join(words), " ".join(norm(p.get("title")))).ratio(), p)
                    for p in res), key=lambda x: x[0], default=(0, None))
        if best[0] >= NEAR:
            rec = {"pmcid": r["pmcid"], "title": r["title"], "preprint": best[1].get("id"),
                   "preprint_title": best[1].get("title"), "server": best[1].get("bookOrReportDetails", {}).get("publisher")
                   or best[1].get("source"), "date": best[1].get("firstPublicationDate"), "sim": round(best[0], 2)}
            (hits if best[0] >= MATCH else near).append(rec)
        time.sleep(0.1)
    json.dump(hits, open(f"{OUT}/preprint_title_hits.json", "w"), indent=1)
    json.dump(near, open(f"{OUT}/preprint_title_near.json", "w"), indent=1)
    print(f"{len(ok)} eligible papers checked; {len(hits)} with a matching preprint (>= {MATCH}); {len(near)} near misses")
    for h in hits + near:
        print(f"  {h['sim']:.2f} {h['pmcid']} | {h['title'][:70]} | {h['preprint']} {h['date']} | {str(h['preprint_title'])[:70]}")


if __name__ == "__main__":
    main()
