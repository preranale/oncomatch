"""Label data/labeling/sample.csv one line at a time. Saves after every answer; safe to quit and resume.

    python scripts/label_cli.py            # label everything
    python scripts/label_cli.py --limit 60 # only the first 60 rows
"""
import argparse
import csv
import textwrap

PARSED = {"c": "correct", "p": "partial", "w": "wrong"}
ABSTAINED = {"n": "not_covered", "m": "missed"}
HELP = """
  For a PARSED line:    c = correct   p = partial   w = wrong
  For an ABSTAINED line: n = not_covered   m = missed
  s = skip   u = undo (go back one)   q = quit (progress is saved)
  Add a note after the key if you like, e.g.   w liver enzyme, not brain
"""


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "nct_id", "kind", "line", "system_output", "label", "note"])
        w.writeheader()
        w.writerows(rows)


def run(path, limit=None, inp=input, out=print):
    rows = load(path)
    total = min(len(rows), limit) if limit else len(rows)
    out(HELP)
    i = 0
    while i < total:
        r = rows[i]
        if r["label"]:
            i += 1
            continue
        abstained = r["system_output"].startswith("(abstained)")
        allowed = ABSTAINED if abstained else PARSED
        done = sum(1 for x in rows[:total] if x["label"])
        out(f"\n--- {done}/{total} labelled | row {i + 1} | {r['kind'].upper()} criterion ---")
        out(textwrap.fill(r["line"], 100))
        out("\nSYSTEM OUTPUT: " + r["system_output"])
        out("OPTIONS: " + "  ".join(f"{k}={v}" for k, v in allowed.items()) + "  s=skip u=undo q=quit")
        ans = inp("> ").strip()
        key, note = (ans[:1].lower(), ans[1:].strip())
        if key == "q":
            break
        if key == "s":
            i += 1
            continue
        if key == "u":
            j = i - 1
            while j >= 0 and not rows[j]["label"]:
                j -= 1
            if j >= 0:
                rows[j]["label"], rows[j]["note"] = "", ""
                i = j
                save(path, rows)
            continue
        if key not in allowed:
            out(f"  '{ans}' is not valid for this line. Use one of: {', '.join(allowed)}")
            continue
        r["label"], r["note"] = allowed[key], note
        save(path, rows)
        i += 1
    save(path, rows)
    labelled = [x["label"] for x in rows[:total] if x["label"]]
    out(f"\nSaved. {len(labelled)}/{total} labelled.")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/labeling/sample.csv")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.path, a.limit)
