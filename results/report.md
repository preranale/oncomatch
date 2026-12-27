# OncoMatch eval report

Synthetic data only. Research prototype, not for clinical use.

## Criteria extraction

| paraphrase bank | criterion recall | unparsed (abstained) | silent errors |
|---|---|---|---|
| A (seen wording) | 1.000 | 0.000 | 0.000 |
| B (unseen wording) | 0.893 | 0.107 | 0.000 |

Field classifier accuracy on unseen wording: ML 0.950 vs keyword rules 0.810.

## Matching (400 patients x 60 trials, records with missing fields)

| system | false-eligible | wrongly ruled out | eligible surfaced | review rate | review hit rate |
|---|---|---|---|---|---|
| oracle-criteria + masked records | 0.000 (482 called eligible) | 0 | 1.000 | 0.051 | 0.704 |
| ml-extracted (bank A) + masked records | 0.000 (482 called eligible) | 0 | 1.000 | 0.051 | 0.704 |
| ml-extracted (bank B) + masked records | 0.000 (210 called eligible) | 0 | 1.000 | 0.082 | 0.576 |
| keyword baseline (bank B text), masked records | 0.664 (3999 called eligible) | 0 | 1.000 | 0.000 | 0.000 |

Truly eligible pairs: 1342 of 24000.
