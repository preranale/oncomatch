"""Evaluation.  python -m oncomatch.evals

Gold: gold structured criteria applied to the FULL patient record (nothing missing).
Prediction: criteria extracted from text, applied to a MASKED patient record (fields missing).

Key safety number: false-eligible rate = of the pairs we call ELIGIBLE, how many are not truly eligible.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .extract import Extractor, keyword_field, training_lines
from .match import ELIGIBLE, INELIGIBLE, REVIEW, keyword_baseline, match
from .synth import make_patients, make_trials, mask_patient

N_TRIALS, N_PATIENTS, SEED = 60, 400, 2026


def world():
    trials = make_trials(N_TRIALS, SEED)
    patients = make_patients(N_PATIENTS, SEED + 1)
    rng = random.Random(SEED + 2)
    masked = [mask_patient(p, rng) for p in patients]
    return trials, patients, masked


def extraction_report(ex, trials):
    out = {}
    for bank in "AB":
        hit = tot = unparsed = total_out = silent = 0
        for t in trials:
            got = ex.extract(t["text_" + bank])
            keys = {c.key() for c in got}
            gold_keys = {g.key() for g in t["gold"]}
            tot += len(t["gold"])
            hit += sum(g.key() in keys for g in t["gold"])
            total_out += len(got)
            unparsed += sum(c.field == "unparsed" for c in got)
            silent += sum(c.field != "unparsed" and c.key() not in gold_keys for c in got)
        out[bank] = {"criterion_recall": hit / tot, "unparsed_rate": unparsed / total_out,
                     "silent_error_rate": silent / total_out}
    X, y = training_lines("B", 150, 123)
    out["field_acc_B_ml"] = sum(ex.clf.predict(x)[0] == t for x, t in zip(X, y)) / len(y)
    out["field_acc_B_keyword"] = sum(keyword_field(x) == t for x, t in zip(X, y)) / len(y)
    return out


def pair_metrics(preds, golds):
    n = len(golds)
    gold_el = [g == ELIGIBLE for g in golds]
    pred_el = [p == ELIGIBLE for p in preds]
    tp = sum(a and b for a, b in zip(pred_el, gold_el))
    surfaced = sum(g and p in (ELIGIBLE, REVIEW) for p, g in zip(preds, gold_el))
    missed = sum(g and p == INELIGIBLE for p, g in zip(preds, gold_el))
    review = [p == REVIEW for p in preds]
    return {
        "pairs": n, "gold_eligible": sum(gold_el),
        "false_eligible_rate": (sum(pred_el) - tp) / max(1, sum(pred_el)),
        "pred_eligible": sum(pred_el),
        "wrongly_ruled_out": missed,
        "eligible_surfaced_recall": surfaced / max(1, sum(gold_el)),
        "review_rate": sum(review) / n,
        "review_hit_rate": sum(r and g for r, g in zip(review, gold_el)) / max(1, sum(review)),
    }


def run():
    trials, patients, masked = world()
    ex = Extractor()
    golds = [match(t["gold"], p)[0] for t in trials for p in patients]
    res = {"extraction": extraction_report(ex, trials), "matching": {}}
    res["matching"]["oracle-criteria + masked records"] = pair_metrics(
        [match(t["gold"], m)[0] for t in trials for m in masked], golds)
    for bank in "AB":
        parsed = {t["id"]: ex.extract(t["text_" + bank]) for t in trials}
        res["matching"][f"ml-extracted (bank {bank}) + masked records"] = pair_metrics(
            [match(parsed[t["id"]], m)[0] for t in trials for m in masked], golds)
    res["matching"]["keyword baseline (bank B text), masked records"] = pair_metrics(
        [keyword_baseline(t["text_B"], m) for t in trials for m in masked], golds)
    return res


def to_markdown(res):
    e = res["extraction"]
    L = ["# OncoMatch eval report", "", "Synthetic data only. Research prototype, not for clinical use.", "",
         "## Criteria extraction", "",
         "| paraphrase bank | criterion recall | unparsed (abstained) | silent errors |", "|---|---|---|---|",
         f"| A (seen wording) | {e['A']['criterion_recall']:.3f} | {e['A']['unparsed_rate']:.3f} | {e['A']['silent_error_rate']:.3f} |",
         f"| B (unseen wording) | {e['B']['criterion_recall']:.3f} | {e['B']['unparsed_rate']:.3f} | {e['B']['silent_error_rate']:.3f} |",
         "", f"Field classifier accuracy on unseen wording: ML {e['field_acc_B_ml']:.3f} vs keyword rules {e['field_acc_B_keyword']:.3f}.",
         "", "## Matching (400 patients x 60 trials, records with missing fields)", "",
         "| system | false-eligible | wrongly ruled out | eligible surfaced | review rate | review hit rate |",
         "|---|---|---|---|---|---|"]
    for k, m in res["matching"].items():
        L.append(f"| {k} | {m['false_eligible_rate']:.3f} ({m['pred_eligible']} called eligible) | {m['wrongly_ruled_out']} | "
                 f"{m['eligible_surfaced_recall']:.3f} | {m['review_rate']:.3f} | {m['review_hit_rate']:.3f} |")
    L += ["", f"Truly eligible pairs: {next(iter(res['matching'].values()))['gold_eligible']} of "
          f"{next(iter(res['matching'].values()))['pairs']}."]
    return "\n".join(L) + "\n"


def main(out_dir="results"):
    res = run()
    Path(out_dir).mkdir(exist_ok=True)
    Path(out_dir, "results.json").write_text(json.dumps(res, indent=2))
    Path(out_dir, "report.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
