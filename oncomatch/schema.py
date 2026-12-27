"""Criteria schema and three-valued evaluation.

A criterion describes a CONDITION. For an inclusion criterion the patient must satisfy it;
for an exclusion criterion the patient must NOT satisfy it. Evaluating a condition on a patient
with missing data gives MET, NOT_MET or UNKNOWN. Unknown is a first-class answer.
"""
from __future__ import annotations

from dataclasses import dataclass

MET, NOT_MET, UNKNOWN = "MET", "NOT_MET", "UNKNOWN"
OK, FAIL = "OK", "FAIL"  # criterion verdicts (after applying inclusion/exclusion)


@dataclass(frozen=True)
class Criterion:
    kind: str            # "inclusion" | "exclusion"
    field: str           # age, ecog, cancer, stage, biomarker, prior_lines, lab, brain_mets, unparsed
    op: str              # ">=", "<=", "==", "between", "has", "?"
    value: tuple = ()    # numbers as floats, or strings, or variants for biomarkers
    name: str = ""       # gene for biomarker, lab name for lab
    source: str = ""     # original text line (not compared)

    def key(self):
        return (self.kind, self.field, self.op, self.value, self.name)


def condition(c: Criterion, p: dict) -> str:
    """Truth of the criterion's condition for patient p. Missing data -> UNKNOWN."""
    f = c.field
    if f == "unparsed":
        return UNKNOWN
    if f == "biomarker":
        v = p["biomarkers"].get(c.name)
        if v is None:
            return UNKNOWN  # not tested is not the same as negative
        if v == "negative":
            return NOT_MET
        return MET if (not c.value or v in c.value) else NOT_MET
    if f == "brain_mets":
        x = p.get("brain_mets")
        return UNKNOWN if x is None else (MET if x == c.value[0] else NOT_MET)
    if f == "cancer":
        return MET if p["cancer"] == c.value[0] else NOT_MET
    x = p["labs"].get(c.name) if f == "lab" else p.get(f)
    if x is None:
        return UNKNOWN
    if c.op == ">=":
        ok = x >= c.value[0]
    elif c.op == "<=":
        ok = x <= c.value[0]
    elif c.op == ">":
        ok = x > c.value[0]
    elif c.op == "<":
        ok = x < c.value[0]
    elif c.op == "==":
        ok = x == c.value[0]
    elif c.op == "between":
        ok = c.value[0] <= x <= c.value[1]
    else:
        return UNKNOWN
    return MET if ok else NOT_MET


def verdict(c: Criterion, p: dict) -> str:
    """OK / FAIL / UNKNOWN for this criterion after applying its kind."""
    t = condition(c, p)
    if t == UNKNOWN:
        return UNKNOWN
    if c.kind == "inclusion":
        return OK if t == MET else FAIL
    return FAIL if t == MET else OK
