"""Draw a FRESH sample of real criterion lines for an honest, held-out measurement.

    python scripts/make_fresh_sample.py                       # round 1: seed 1, avoids labeled_v1.csv
    python scripts/make_fresh_sample.py --seed 2 --out data/labeling/sample_fresh2.csv \\
        --exclude data/labeling/labeled_v1.csv data/labeling/labeled_fresh_v1.csv

Every line already labelled (or overlapping one) is excluded, so fixes written while looking at earlier
labels cannot flatter the new measurement.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.extract import Extractor  # noqa: E402
from oncomatch.realdata import describe, label_sample, load_trials, profile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="data/labeling/sample_fresh.csv")
ap.add_argument("--exclude", nargs="+", default=["data/labeling/labeled_v1.csv"])
a = ap.parse_args()

dev = []
for path in a.exclude:
    with open(path, newline="", encoding="utf-8-sig") as f:
        dev += [(r["nct_id"], r["line"].strip().lower()) for r in csv.DictReader(f)]


def seen(nct, line):
    line = line.strip().lower()
    return any(n == nct and (line in d or d in line) for n, d in dev)


trials = load_trials("data/raw/trials.jsonl")
rows = [r for r in profile(trials, Extractor()) if not seen(r["nct_id"], r["line"])]
parsed = sum(1 for r in rows if r["criterion"])
print(f"{len(rows)} lines not seen in {len(a.exclude)} labelled file(s); the parser parses {parsed} ({parsed / len(rows):.0%}).")
sample = label_sample(rows, seed=a.seed)

with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "nct_id", "kind", "line", "system_output", "label", "note"])
    for i, r in enumerate(sample):
        w.writerow([i, r["nct_id"], r["kind"], r["line"], describe(r["criterion"]), "", ""])
print(f"Wrote {len(sample)} lines to {a.out}")
