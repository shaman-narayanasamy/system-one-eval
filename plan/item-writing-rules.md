# Item-writing rules: post-release paper set (`epmc2026`), frozen 2026-09-30

One yes/no item per paper. The writer (Claude, `claude-opus-5-5`) sees the title and the full
abstract, including the conclusion; the systems see only the abstract without its conclusion.

1. **Question**: one research question about the paper's main finding, answerable from what the
   study measured. Plain wording, no copied sentences from the conclusion.
2. **Answer key** (`yes`, `no` or `maybe`) comes from the authors' own conclusion, not from the
   writer's judgement of the evidence. `maybe` when the conclusion is explicitly inconclusive; these
   are scored separately, as PubMedQA `maybe` is.
3. **"No" items**: ask about a contrast or effect the study actually tested whose stated result is
   null or in the other direction. Never ask about a claim the study did not test, and never
   negate a finding by rewording alone ("Does X not increase Y?").
4. **Skip** a paper (record the reason) when no single question has an answer the conclusion fixes,
   e.g. purely descriptive studies with no tested contrast.
5. Aim for a balanced yes/no mix but never force it; report the achieved mix.
6. Record for each item: the question, the key, the conclusion sentence that fixes it, and whether
   the answer is stated in the abstract-without-conclusion (lookup) or needs inference.
