"""Matching with abstention, plus a keyword baseline."""
from __future__ import annotations

import re

from .schema import FAIL, OK, UNKNOWN, verdict
from .synth import CANCER_TEXT, GENES

ELIGIBLE, INELIGIBLE, REVIEW = "ELIGIBLE", "INELIGIBLE", "NEEDS_REVIEW"


def match(criteria, patient):
    """ELIGIBLE only if every criterion is known and satisfied; INELIGIBLE if any is definitely failed;
    otherwise NEEDS_REVIEW with the list of unknown criteria. A definite failure beats unknowns."""
    fails, unknown = [], []
    for c in criteria:
        v = verdict(c, patient)
        if v == FAIL:
            fails.append(c)
        elif v == UNKNOWN:
            unknown.append(c)
    if fails:
        return INELIGIBLE, {"failed": fails, "unknown": unknown}
    if unknown:
        return REVIEW, {"failed": [], "unknown": unknown}
    return ELIGIBLE, {"failed": [], "unknown": []}


def keyword_baseline(text: str, patient):
    """What a quick script does: same cancer type and no named gene is negative. Ignores everything else."""
    t = text.lower()
    code = next((c for c, name in CANCER_TEXT.items() if name in t or (c == "NSCLC" and "nsclc" in t)), None)
    if code != patient["cancer"]:
        return INELIGIBLE
    inc = t.split("exclusion criteria")[0]
    for g in GENES:
        if re.search(rf"\b{g.lower()}\b", inc) and patient["biomarkers"].get(g) == "negative":
            return INELIGIBLE
    return ELIGIBLE
