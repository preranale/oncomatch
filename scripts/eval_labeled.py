"""Re-run the current extractor on every hand-labelled line and compare with the old output + label.

    python scripts/eval_labeled.py [data/labeling/labeled_fresh_v1.csv]

IMPORTANT: these 120 lines are the DEV set. The fixes were written while looking at them, so passing here
shows the bugs are fixed, not that the system generalises. Measure generalisation on fresh lines.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.extract import Extractor  # noqa: E402
from oncomatch.realdata import analyse_line, describe, split_sentences  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "data/labeling/labeled_v1.csv"
with open(path, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
ex = Extractor()


def new_output(kind, line):
    for sent in split_sentences(line) or [line]:
        c = analyse_line(ex, kind, sent)["criterion"]
        if c is not None:
            return describe(c)
    return "(abstained)"


tally, review = Counter(), []
for r in rows:
    new, old, lab = new_output(r["kind"], r["line"]), r["system_output"], r["label"]
    if lab == "correct":
        key = "correct: still parsed the same" if new == old else "correct: CHANGED (check)"
    elif lab in ("partial", "wrong"):
        key = ("bad: now abstains (fixed)" if new == "(abstained)" else
               "bad: STILL parsed the same" if new == old else "bad: parsed differently (check)")
    elif lab == "missed":
        key = "missed: still abstains" if new == "(abstained)" else "missed: now parsed (check)"
    else:
        key = "not_covered: still abstains" if new == "(abstained)" else "not_covered: NOW PARSED (check)"
    tally[key] += 1
    if "check" in key or "STILL" in key or "CHECK" in key:
        review.append((key, r, new))

print(f"Outcome by old label ({len(rows)} labelled lines in {path}):")
for k, v in sorted(tally.items()):
    print(f"  {v:3d}  {k}")
if review:
    print("\nLines to look at:")
    for key, r, new in review:
        print(f"\n[{r['id']}] {key}\n  {r['line'][:200]}\n  old: {r['system_output']}\n  new: {new}\n  my label: {r['label']}  {r['note']}")
