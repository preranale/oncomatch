# OncoMatch

A clinical-trial eligibility matcher for precision oncology that **abstains instead of guessing**.

Given a trial's free-text eligibility criteria and a patient record that may have missing fields (untested biomarkers, no labs yet), it answers `ELIGIBLE`, `INELIGIBLE` or `NEEDS_REVIEW`, and lists which criteria are unknown.

> Research prototype: **synthetic patients, real trial text** (public ClinicalTrials.gov). Not medical software, not for clinical use. No real patient data, and nothing from any employer or sponsor, is in this repo.

## Why this design

In trial matching, telling a patient they qualify when they don't is the costly error. So:

- **Three-valued logic.** A criterion is met, not met, or unknown. "Biomarker not tested" is never treated as negative.
- **A definite failure beats unknowns.** One failed inclusion rules the trial out even if other fields are missing.
- **Abstention on parse failure.** If the extractor is unsure about a line, it becomes an `unparsed` criterion, which forces review.

## What is here

| file | what it does |
|---|---|
| `schema.py` | criteria schema, three-valued evaluation, inclusion vs exclusion handling |
| `synth.py` | synthetic patients (with realistic missingness) and trials with gold criteria, rendered in two wording banks |
| `extract.py` | ML field classifier (TF-IDF char n-grams + logistic regression) trained on wording A, plus a rule-based value parser; low confidence becomes `unparsed` |
| `match.py` | the matcher and a keyword baseline |
| `evals.py` | extraction and matching metrics, report generator |

## Run it

```
pip install numpy scikit-learn pytest
python -m pytest -q             # 101 tests
python -m oncomatch.evals       # ~2 s, writes results/report.md
```

## Results (synthetic, seed fixed)

| | unseen wording |
|---|---|
| field classifier accuracy: ML vs keyword rules | 0.950 vs 0.810 |
| criterion recall (seen wording / unseen wording) | 1.000 / 0.893 |
| silent parse errors | 0.000 |

| system (400 patients x 60 trials, records with missing fields) | false-eligible | called eligible |
|---|---|---|
| ML-extracted criteria, unseen wording | 0.000 | 210 |
| keyword baseline | 0.664 | 3999 |

On unseen wording the system abstains more (sends 8.2% of pairs to review versus 5.1% on seen wording) instead of making errors.

## Results on real ClinicalTrials.gov text

The synthetic numbers above are flattering, because the text comes from templates. So the extractor was run on **143 real trials** (NSCLC, breast, colorectal, melanoma) from the ClinicalTrials.gov API, which split into 3,469 criterion lines.

**How it was measured.** Lines were sampled (60 parsed + 60 abstained), labelled by hand as `correct` / `partial` / `wrong` (for parsed lines) or `not_covered` / `missed` (for abstained lines), and the parser was fixed in rounds. Each "after" number below comes from a **new sample the fixes never saw**; a sample used for fixing is never reused as the final measurement.

| parsed lines | original parser | after round 1 (fresh sample) | after round 2 (fresh sample, held out) |
|---|---|---|---|
| fully correct | 35% | 62% | **77%** |
| partly right | 20% | 22% | 18% |
| **wrong** | **45%** | 17% | **5%** |

| abstained lines | original | round 1 | round 2 |
|---|---|---|---|
| should have parsed (missed) | 12% | 3% | 0% |

What this shows:

- The first version, which looked perfect on synthetic text (0% silent errors), was **silently wrong on 45% of the real lines it parsed**. Typical failures: "non-melanoma" read as melanoma, immune side-effects read as a prior line of therapy, "prior treatment with KRAS G12C inhibitors" read as having the G12C mutation, "19del" dropped from a variant list.
- Making the parser abstain on anything with alternatives, drug mentions, subgroups or qualifiers cut wrong parses to 5% (3 of 60), at the price of coverage: the rule-based parser now handles only about **5% of all real criterion lines**. The other ~95% go to review. That is the case for the LLM extractor in Step 3, measured on the same labelled sets.
- Each bug found is pinned by a regression test built from the real line (`tests/test_real_regressions.py`).

**Caveats, stated plainly:** the labels were made by an AI assistant (Claude) and spot-checked by the author, not by a clinician. 3 wrong lines out of 60 is a small sample, so the true rate has a wide error bar. For brain-metastasis exclusions the qualifier ("untreated", "symptomatic") is not modelled, and such lines were counted correct; a patient with treated, stable metastases could be wrongly ruled out. Lines are scored one at a time, so cohort-level logic is out of scope.

Reproduce: `python scripts/make_fresh_sample.py`, `python scripts/apply_labels.py ...`, `python scripts/eval_labeled.py <labeled csv>`.

## Honest limits

- Patients, trials and eligibility text are all generated. The text comes from templates, so the extraction results show the method works on this grammar, not on real ClinicalTrials.gov text, which is far messier (nested logic, time windows, ranges of lab values, free-form exceptions). The 0.000 silent-error figure applies to this synthetic grammar only; the real-data section above shows what happens on real text.
- The matcher's invariant (a masked record can never flip a correct answer) is proven by a test, but it assumes the criteria were extracted correctly.
- Criteria types are limited to 8 fields. There is no ontology mapping (e.g. disease names to standard codes), no temporal reasoning and no OR/AND nesting.
- Patients are still synthetic. Only the trial text is real. Matching on real patients would need approved, de-identified data.
- The rule-based parser handles ~5% of real lines (see above); coverage is the open problem.

## Roadmap (one step at a time)

- [x] **Step 1:** core matcher, synthetic data, evaluation, tests
- [x] **Step 2:** real ClinicalTrials.gov criteria, 360 hand-labelled lines, parser rebuilt to abstain (45% -> 5% wrong)
- [ ] **Step 3:** LLM extractor behind the same interface, compared on recall, silent errors and cost
- [ ] **Step 4:** multi-agent layer (extractor, verifier, clarifier) with every action logged
- [ ] **Step 5:** CIViC biomarker evidence and variant normalization
