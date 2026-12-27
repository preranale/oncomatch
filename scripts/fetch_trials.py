"""Download real trial eligibility text. Run from the repo root:

    python scripts/fetch_trials.py

Writes data/raw/trials.jsonl (one trial per line). Needs internet, no extra packages.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.ctgov import fetch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--conds", nargs="+", default=["non-small cell lung cancer", "breast cancer",
                                               "colorectal cancer", "melanoma"])
ap.add_argument("--per-cond", type=int, default=40)
ap.add_argument("--term", default="mutation", help="extra search term to favour biomarker trials")
ap.add_argument("--out", default="data/raw/trials.jsonl")
a = ap.parse_args()

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
seen, rows = set(), []
for cond in a.conds:
    got = fetch(cond, a.per_cond, term=a.term)
    new = [r for r in got if r["nct_id"] not in seen]
    seen.update(r["nct_id"] for r in new)
    rows += [{**r, "query": cond} for r in new]
    print(f"{cond}: {len(new)} trials")
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"saved {len(rows)} trials to {a.out}")
if rows:
    print("\nSample:\n", rows[0]["nct_id"], rows[0]["title"], "\n", rows[0]["eligibility"][:500])
