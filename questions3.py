"""Question lookup for the post-release paper set (planned 2026-09-30, see plan/analysis-plan.md).

No new wording: `epmc2026` and `epmc2026_sn` reuse the frozen round-1 PubMedQA question verbatim,
so the task is identical to PubMedQA and the rows carry the version-1 hash. Per-item research
questions are data (written under plan/item-writing-rules.md), not question wording.
"""
import questions as Q1
import questions2 as Q2

SETS3 = ["epmc2026", "epmc2026_sn", "epmc2026b"]   # epmc2026b added 2026-10-13: same frozen question


def lookup(name):
    """(question, questions version) for any set in rounds 1-3."""
    if name in SETS3:
        return Q1.QUESTIONS["pubmedqa"], Q1.VERSION
    return Q2.lookup(name)
