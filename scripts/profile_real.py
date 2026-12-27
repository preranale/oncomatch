"""Profile the extractor on real trials and write a sheet to hand-label.

    python scripts/profile_real.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.extract import Extractor  # noqa: E402
from oncomatch.realdata import describe, label_sample, load_trials, profile, summary  # noqa: E402

trials = load_trials("data/raw/trials.jsonl")
ex = Extractor()
rows = profile(trials, ex)
s = summary(rows)
print(f"{len(trials)} trials -> {s['lines']} criterion lines (median {s['median_line_chars']} characters)")
print(f"parsed: {s['parsed']} ({s['parsed_share']:.0%}), abstained: {s['abstained']}")
print("parsed by field:", s["by_field"])

print("\nA few parsed lines to eyeball:")
shown = {}
for r in rows:
    c = r["criterion"]
    if c and shown.get(c.field, 0) < 2:
        shown[c.field] = shown.get(c.field, 0) + 1
        print(f"  [{c.field}] {r['line'][:150]}\n      -> {describe(c)}")

sample = label_sample(rows)
Path("data/labeling").mkdir(parents=True, exist_ok=True)
out = "data/labeling/sample.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "nct_id", "kind", "line", "system_output", "label", "note"])
    for i, r in enumerate(sample):
        w.writerow([i, r["nct_id"], r["kind"], r["line"], describe(r["criterion"]), "", ""])
print(f"\nWrote {len(sample)} lines to {out} for hand-labelling (fill the 'label' column).")
