"""Draw a FRESH sample of real criterion lines for an honest, held-out measurement.

    python scripts/make_fresh_sample.py

Excludes every line (and any line overlapping one) from the 120 dev lines in labeled_v1.csv, so the fixes
we wrote while looking at those lines cannot flatter the result. Writes data/labeling/sample_fresh.csv.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.extract import Extractor  # noqa: E402
from oncomatch.realdata import describe, label_sample, load_trials, profile  # noqa: E402

SEED = 1  # the dev sample used seed 0

with open("data/labeling/labeled_v1.csv", newline="", encoding="utf-8-sig") as f:
    dev = [(r["nct_id"], r["line"].strip().lower()) for r in csv.DictReader(f)]


def seen(nct, line):
    line = line.strip().lower()
    return any(n == nct and (line in d or d in line) for n, d in dev)


trials = load_trials("data/raw/trials.jsonl")
rows = [r for r in profile(trials, Extractor()) if not seen(r["nct_id"], r["line"])]
parsed = sum(1 for r in rows if r["criterion"])
print(f"{len(rows)} lines not seen in the dev sample; the fixed parser parses {parsed} ({parsed / len(rows):.0%}).")
sample = label_sample(rows, seed=SEED)

out = "data/labeling/sample_fresh.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "nct_id", "kind", "line", "system_output", "label", "note"])
    for i, r in enumerate(sample):
        w.writerow([i, r["nct_id"], r["kind"], r["line"], describe(r["criterion"]), "", ""])
print(f"Wrote {len(sample)} lines to {out}")
