"""Run the LLM extractor over a sample sheet and write a sheet ready for hand-labelling.

    export GEMINI_API_KEY="..."; export GEMINI_MODEL="..."
    python scripts/run_llm.py --sample data/labeling/sample_r4.csv --out data/labeling/sample_r4_llm.csv

Every model reply is cached in data/llm_cache.jsonl, so re-running costs nothing and stopping/restarting is safe.
Writes <out> (same 7 columns as the other sample sheets, with the LLM's output) and <out minus .csv>_view.csv
(line, rule-parser output, LLM output, reason) which is easiest to read.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.llm import GeminiClient  # noqa: E402
from oncomatch.llm_extract import LLMExtractor  # noqa: E402
from oncomatch.realdata import describe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

with open(a.sample, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
client = GeminiClient()
ex = LLMExtractor(client)
print(f"model: {client.model}   lines: {len(rows)}   (about {client.min_gap:.0f}s between fresh calls)")

out, view = [], []
for i, r in enumerate(rows):
    c, why = ex.parse(r["kind"], r["line"])
    mine = describe(c) if c else "(abstained)"
    out.append({"id": r["id"], "nct_id": r["nct_id"], "kind": r["kind"], "line": r["line"], "system_output": mine, "label": "", "note": ""})
    view.append({"id": r["id"], "kind": r["kind"], "line": r["line"], "rule_output": r["system_output"], "llm_output": mine, "reason": "" if c else why})
    if (i + 1) % 10 == 0:
        print(f"  {i + 1}/{len(rows)}   fresh calls {client.calls}, from cache {client.cache_hits}")

with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
vp = a.out[:-4] + "_view.csv"
with open(vp, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(view[0]))
    w.writeheader()
    w.writerows(view)
parsed = sum(1 for o in out if o["system_output"] != "(abstained)")
print(f"\nLLM parsed {parsed} of {len(out)} lines ({parsed / len(out):.0%}); fresh calls {client.calls}, cache hits {client.cache_hits}, "
      f"tokens in/out {client.tokens_in}/{client.tokens_out}")
print(f"Wrote {a.out} and {vp}")
