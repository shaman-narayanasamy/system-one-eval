# Agent entry point: system-one-eval

Code repository of the benchmark study. Project state, decisions and open items live in the
context repository `~/Work/repositories/system-one-eval-context` (read its `MANIFEST.md` and
`STATUS.md` first).

## Rules

1. **`questions.py` is frozen.** Changing wording after results exist invalidates comparisons.
   Add a new question version and log a deviation in `plan/analysis-plan.md` instead.
2. **Every change made after seeing results is logged** in the plan's Deviations section, dated,
   with the reason. Post-hoc analyses are labelled post hoc in the reports.
3. **Pin model versions.** Hosted Jev uses `jev-1.13.0`, never the moving `jev-latest` alias.
   Local models record package version and weights revision in every row.
4. **Never print or commit the API key.** It lives in `.env` (gitignored). `check_key.py` confirms
   it works without printing it.
5. **Validation marks are human.** The 74-item blinded sheet is marked by a person. A model may be
   a second rater, labelled as such, never ground truth.
6. **Contamination is checked before scoring a new system** (search item spans in its published
   training data) and the result is reported either way.
