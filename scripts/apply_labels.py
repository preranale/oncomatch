"""Merge labels into the sample sheet, check them for consistency, and summarise.

    python scripts/apply_labels.py              # writes data/labeling/labeled_v1.csv and prints the summary
    python scripts/apply_labels.py --check 20   # also prints 20 random rows for you to spot-check
"""
import argparse
import csv
import random
from collections import Counter, defaultdict

PARSED_OK = {"correct", "partial", "wrong"}
ABSTAINED_OK = {"not_covered", "missed"}


def merge(sample_path, labels_path, out_path):
    with open(sample_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with open(labels_path, newline="", encoding="utf-8") as f:
        claude = {r["id"]: r for r in csv.DictReader(f)}
    for r in rows:
        if r["label"]:
            r["labeler"] = "human"
        else:
            c = claude[r["id"]]
            r["label"], r["note"], r["labeler"] = c["label"], c["note"], "claude"
        abstained = r["system_output"].startswith("(abstained)")
        allowed = ABSTAINED_OK if abstained else PARSED_OK
        if r["label"] not in allowed:
            raise ValueError(f"row {r['id']}: label '{r['label']}' not allowed for "
                             f"{'abstained' if abstained else 'parsed'} line: {r['line'][:60]}")
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "nct_id", "kind", "line", "system_output", "label", "note", "labeler"])
        w.writeheader()
        w.writerows(rows)
    return rows


def summarise(rows):
    parsed = [r for r in rows if not r["system_output"].startswith("(abstained)")]
    absn = [r for r in rows if r["system_output"].startswith("(abstained)")]
    pc, ac = Counter(r["label"] for r in parsed), Counter(r["label"] for r in absn)
    out = [f"Parsed lines: {len(parsed)}  -> correct {pc['correct']} ({pc['correct']/max(1,len(parsed)):.0%}), "
           f"partial {pc['partial']} ({pc['partial']/max(1,len(parsed)):.0%}), wrong {pc['wrong']} ({pc['wrong']/max(1,len(parsed)):.0%})",
           f"Abstained lines: {len(absn)} -> not_covered {ac['not_covered']}, missed {ac['missed']} "
           f"({ac['missed']/max(1,len(absn)):.0%} of abstentions should have been parsed)",
           "", "By field (parsed lines only):"]
    by = defaultdict(Counter)
    for r in parsed:
        by[r["system_output"].split()[0]][r["label"]] += 1
    for k, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
        out.append(f"  {k:12s} n={sum(c.values()):2d}  correct {c['correct']:2d}  partial {c['partial']:2d}  wrong {c['wrong']:2d}")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="data/labeling/sample.csv")
    ap.add_argument("--labels", default="data/labeling/labels_claude.csv")
    ap.add_argument("--out", default="data/labeling/labeled_v1.csv")
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    rows = merge(a.sample, a.labels, a.out)
    print(summarise(rows))
    print(f"\nWrote {a.out}  (labeler column says who labelled each row)")
    if a.check:
        print(f"\n=== {a.check} random rows to spot-check ===")
        for r in random.Random(1).sample(rows, a.check):
            print(f"\n[{r['id']}] {r['kind']}: {r['line'][:220]}\n   system: {r['system_output']}\n   label : {r['label']}  {('- ' + r['note']) if r['note'] else ''}")
