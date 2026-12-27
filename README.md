# OncoMatch

A clinical-trial eligibility matcher for precision oncology that **abstains instead of guessing**.

Given a trial's free-text eligibility criteria and a patient record that may have missing fields (untested biomarkers, no labs yet), it answers `ELIGIBLE`, `INELIGIBLE` or `NEEDS_REVIEW`, and lists which criteria are unknown.

> Research prototype on **synthetic data**. Not medical software, not for clinical use. No real patient data, and nothing from any employer or sponsor, is in this repo.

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
python -m pytest -q             # 10 tests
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

## Honest limits

- Patients, trials and eligibility text are all generated. The text comes from templates, so the extraction results show the method works on this grammar, not on real ClinicalTrials.gov text, which is far messier (nested logic, time windows, ranges of lab values, free-form exceptions). The 0.000 silent-error figure applies to this synthetic grammar only.
- The matcher's invariant (a masked record can never flip a correct answer) is proven by a test, but it assumes the criteria were extracted correctly.
- Criteria types are limited to 8 fields. There is no ontology mapping (e.g. disease names to standard codes), no temporal reasoning and no OR/AND nesting.
- The public data sources (ClinicalTrials.gov API, CIViC, ClinVar, NCBI) were not reachable from the environment this was built in, so nothing here has touched real data.

## Roadmap (one step at a time)

- [x] **Step 1:** core matcher, synthetic data, evaluation, tests (this commit)
- [ ] **Step 2:** real ClinicalTrials.gov criteria and a hand-labelled test set
- [ ] **Step 3:** LLM extractor behind the same interface, compared on recall, silent errors and cost
- [ ] **Step 4:** multi-agent layer (extractor, verifier, clarifier) with every action logged
- [ ] **Step 5:** CIViC biomarker evidence and variant normalization

## Next steps

1. Pull real eligibility text from the ClinicalTrials.gov API v2 and measure how much the template-trained extractor degrades. Hand-label 50 criteria as an honest test set.
2. Add an LLM extractor behind the same `extract(text)` interface and compare it to the ML extractor on recall, silent errors and cost.
3. Add biomarker evidence from CIViC (open data) so each match shows why the biomarker matters.
4. Normalize variants (HGVS) and disease names to standard vocabularies.
5. Wrap it as an agent: ask for the missing field, then re-run the match, with every action logged.
