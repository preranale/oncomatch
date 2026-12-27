"""Work with real eligibility text: split it into criterion lines and profile the extractor on it."""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

from .extract import CONF_MIN, parse_line

_BULLET = re.compile(r"^\s*(?:[\*\-•–]|\d{1,2}[\.\)])\s+")
_HEADER = re.compile(r"^\s*\**\s*(inclusion|exclusion)\s+criteria\s*:?\s*\**\s*$", re.I)


_INLINE_HEADER = re.compile(r"\s*\(?\b(?:Key\s+)?(Inclusion|Exclusion)\s+Criteria\b[^\n]*")
_SENTENCE = re.compile(r"(?<=[a-z0-9\)\]])\.\s+(?=[A-Z])")


_EXCEPTION_START = re.compile(r"^(if|unless|except|exceptions?|however|provided|participants? .{0,60}\bmay\b|patients? .{0,60}\bmay\b)", re.I)


def split_sentences(line: str):
    """Split into sentences, but keep an exception sentence ('If ... they may be eligible') glued to the
    sentence it qualifies, so the parser sees the condition and abstains instead of dropping the exception."""
    out = []
    for x in (x.strip() for x in _SENTENCE.split(line)):
        if not x:
            continue
        if out and _EXCEPTION_START.match(x):
            out[-1] += ". " + x
        else:
            out.append(x)
    return out


def split_criteria(text: str):
    """Criterion lines from raw eligibility text; see _split_lines for the rules. Each line is also split
    into sentences, so 'ECOG 0 or 1. Patients must have adequate function:' becomes two criteria."""
    out = []
    for kind, line in _split_lines(text):
        out += [(kind, x) for x in split_sentences(line)]
    return out


def _split_lines(text: str):
    """Return [(kind, line)]. Bullets start a criterion; unbulleted lines continue the previous one.
    Text before any header counts as inclusion (flagged by the caller if no header was seen)."""
    kind, out, cur = "inclusion", [], None
    # a header glued onto the end of a line ("... ECOG 0-1 Key Exclusion Criteria (Module 2)") becomes its own line
    text = "\n".join(_INLINE_HEADER.sub(lambda m: "\n" + m.group(1) + " Criteria:", ln) if not _HEADER.match(ln) else ln
                     for ln in text.replace("\r", "").split("\n"))
    lines = text.split("\n")
    has_bullets = any(_BULLET.match(x) for x in lines)  # no bullets at all: every line is its own criterion
    for raw in lines:
        if not raw.strip():
            continue
        h = _HEADER.match(raw)
        if h:
            if cur:
                out.append(cur)
                cur = None
            kind = h.group(1).lower()
            continue
        if _BULLET.match(raw):
            if cur:
                out.append(cur)
            cur = (kind, _BULLET.sub("", raw).strip())
        elif cur and has_bullets:
            cur = (cur[0], cur[1] + " " + raw.strip())
        elif cur:
            out.append(cur)
            cur = (kind, raw.strip())
        else:
            cur = (kind, raw.strip())
    if cur:
        out.append(cur)
    return out


def load_trials(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def analyse_line(ex, kind, line):
    field, conf = ex.clf.predict(line)
    field = str(field)
    c = parse_line(kind, field, line) if conf >= CONF_MIN else None
    return {"kind": kind, "line": line, "field_guess": field, "conf": round(conf, 3), "criterion": c}


def describe(c):
    return "(abstained)" if c is None else f"{c.field} {c.op} {c.value} {c.name}".strip()


def profile(trials, ex):
    rows = []
    for t in trials:
        for kind, line in split_criteria(t["eligibility"]):
            rows.append({"nct_id": t["nct_id"], **analyse_line(ex, kind, line)})
    return rows


def summary(rows):
    n = len(rows)
    parsed = [r for r in rows if r["criterion"] is not None]
    by_field = Counter(r["criterion"].field for r in parsed)
    return {"lines": n, "parsed": len(parsed), "abstained": n - len(parsed),
            "parsed_share": len(parsed) / max(1, n), "by_field": dict(by_field),
            "median_line_chars": sorted(len(r["line"]) for r in rows)[n // 2] if n else 0}


def label_sample(rows, n_parsed=60, n_abstained=60, seed=0):
    """Stratified sample: parsed lines spread across fields, plus abstained lines."""
    rng = random.Random(seed)
    parsed, absn = defaultdict(list), []
    for r in rows:
        (parsed[r["criterion"].field] if r["criterion"] else absn).append(r)
    for v in parsed.values():
        rng.shuffle(v)
    pick, fields = [], sorted(parsed)
    while len(pick) < n_parsed and any(parsed[f] for f in fields):
        for f in fields:
            if parsed[f] and len(pick) < n_parsed:
                pick.append(parsed[f].pop())
    rng.shuffle(absn)
    out = pick + absn[:n_abstained]
    rng.shuffle(out)
    return out
