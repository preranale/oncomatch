"""Synthetic patients and trials. No real patient data exists anywhere in this project.

Eligibility text is rendered from structured gold criteria using two paraphrase banks:
bank A trains the field classifier, bank B uses different wording to test generalisation.
"""
from __future__ import annotations

import random

from .schema import Criterion

GENES = {"EGFR": ["L858R", "exon 19 deletion", "T790M"], "KRAS": ["G12C", "G12D"],
         "BRAF": ["V600E"], "ALK": ["fusion"], "HER2": ["amplification"]}
CANCERS = ["NSCLC", "breast", "colorectal", "melanoma"]
CANCER_TEXT = {"NSCLC": "non-small cell lung cancer", "breast": "breast cancer",
               "colorectal": "colorectal cancer", "melanoma": "melanoma"}
CANCER_GENES = {"NSCLC": ["EGFR", "KRAS", "ALK", "BRAF"], "breast": ["HER2"],
                "colorectal": ["KRAS", "BRAF"], "melanoma": ["BRAF"]}
LABS = ["creatinine", "anc", "platelets"]
LAB_UNIT = {"creatinine": "mg/dL", "anc": "10^9/L", "platelets": "10^9/L"}
LAB_NAME = {"A": {"creatinine": "Serum creatinine", "anc": "ANC", "platelets": "Platelets"},
            "B": {"creatinine": "Creatinine", "anc": "Absolute neutrophil count", "platelets": "Platelet count"}}

# --------------------------------------------------------------------------- patients


def make_patient(rng: random.Random, i: int) -> dict:
    cancer = rng.choices(CANCERS, weights=[0.4, 0.25, 0.2, 0.15])[0]
    bm = {}
    for g, vs in GENES.items():
        bm[g] = rng.choice(vs) if rng.random() < 0.22 else "negative"
    return {
        "id": f"P{i:04d}",
        "age": float(min(90, max(25, round(rng.gauss(62, 12))))),
        "sex": rng.choice(["F", "M"]),
        "cancer": cancer,
        "stage": float(rng.choices([1, 2, 3, 4], weights=[0.1, 0.2, 0.3, 0.4])[0]),
        "ecog": float(rng.choices([0, 1, 2, 3], weights=[0.3, 0.4, 0.2, 0.1])[0]),
        "prior_lines": float(rng.choices([0, 1, 2, 3, 4], weights=[0.3, 0.3, 0.2, 0.15, 0.05])[0]),
        "brain_mets": rng.random() < 0.15,
        "labs": {"creatinine": round(min(3.0, max(0.4, rng.gauss(1.0, 0.3))), 2),
                 "anc": round(max(0.3, rng.gauss(3.5, 1.2)), 2),
                 "platelets": float(round(max(30, rng.gauss(230, 70))))},
        "biomarkers": bm,
    }


def mask_patient(p: dict, rng: random.Random, rate: float = 1.0) -> dict:
    """Simulate incomplete records. Age, sex, cancer and stage are always present."""
    q = {**p, "labs": dict(p["labs"]), "biomarkers": dict(p["biomarkers"])}
    if rng.random() < 0.15 * rate:
        q["ecog"] = None
    if rng.random() < 0.10 * rate:
        q["prior_lines"] = None
    if rng.random() < 0.25 * rate:
        q["brain_mets"] = None
    for lab in LABS:
        if rng.random() < 0.25 * rate:
            q["labs"][lab] = None
    for g in GENES:
        if rng.random() < 0.35 * rate:
            del q["biomarkers"][g]  # untested
    return q


# --------------------------------------------------------------------------- trials


def make_criteria(rng: random.Random) -> list[Criterion]:
    cancer = rng.choice(CANCERS)
    C = [Criterion("inclusion", "cancer", "==", (cancer,))]
    if rng.random() < 0.7:
        C.append(Criterion("inclusion", "age", ">=", (18.0,)))
    else:
        C.append(Criterion("inclusion", "age", "between", (18.0, float(rng.choice([75, 80])))))
    n = float(rng.choice([1, 2]))
    C.append(Criterion("inclusion", "ecog", "between", (0.0, n)) if rng.random() < 0.5
             else Criterion("inclusion", "ecog", "<=", (n,)))
    if rng.random() < 0.5:
        C.append(Criterion("inclusion", "stage", *rng.choice([(">=", (3.0,)), ("==", (4.0,))])))
    genes = CANCER_GENES[cancer]
    used = set()
    if rng.random() < 0.55:
        g = rng.choice(genes)
        used.add(g)
        vs = tuple(sorted(rng.sample(GENES[g], rng.randint(1, len(GENES[g]))))) if rng.random() > 0.2 else ()
        C.append(Criterion("inclusion", "biomarker", "has", vs, g))
    others = [g for g in genes if g not in used]
    if others and rng.random() < 0.2:
        C.append(Criterion("exclusion", "biomarker", "has", (), rng.choice(others)))
    if rng.random() < 0.6:
        n = float(rng.choice([0, 1, 2, 3]))
        C.append(Criterion("inclusion", "prior_lines", "<=", (n,)) if rng.random() < 0.85
                 else Criterion("inclusion", "prior_lines", ">=", (1.0,)))
    for lab in rng.sample(LABS, rng.randint(1, 3)):
        if lab == "creatinine":
            C.append(Criterion("inclusion", "lab", "<=", (rng.choice([1.5, 2.0]),), lab))
        elif lab == "anc":
            C.append(Criterion("inclusion", "lab", ">=", (rng.choice([1.0, 1.5]),), lab))
        else:
            C.append(Criterion("inclusion", "lab", ">=", (float(rng.choice([75, 100])),), lab))
    if rng.random() < 0.6:
        C.append(Criterion("exclusion", "brain_mets", "has", (True,)))
    return C


# --------------------------------------------------------------------------- rendering

T = {
    ("age", ">="): {"A": ["Age {a} years or older", "Age at least {a} years"],
                    "B": ["Adults aged {a}+", "Minimum age of {a}"]},
    ("age", "between"): {"A": ["Age between {a} and {b} years", "Aged {a} to {b} years"],
                         "B": ["Patients {a}-{b} years old", "Age range {a} through {b}"]},
    ("ecog", "between"): {"A": ["ECOG performance status {a}-{b}", "ECOG {a} to {b}"],
                          "B": ["ECOG PS between {a} and {b}", "Good performance status, ECOG {a}-{b}"]},
    ("ecog", "<="): {"A": ["ECOG performance status {b} or less", "ECOG ≤ {b}"],
                     "B": ["ECOG no higher than {b}", "Performance status (ECOG) at most {b}"]},
    ("cancer", "=="): {"A": ["Histologically confirmed {name}", "Diagnosis of {name}"],
                       "B": ["Biopsy-proven {name}", "Patients with {name}"]},
    ("stage", "=="): {"A": ["Stage IV disease", "Metastatic disease (Stage IV)"],
                      "B": ["Stage 4 (metastatic) cancer", "Metastatic cancer, stage 4"]},
    ("stage", ">="): {"A": ["Stage III or IV disease", "Locally advanced or metastatic (Stage III-IV)"],
                      "B": ["Advanced-stage cancer, stage 3 or 4", "Stage 3-4 disease"]},
    ("biomarker", "variants"): {"A": ["Documented {gene} {v} mutation", "{gene} {v} confirmed by NGS"],
                                "B": ["Tumor harbors {gene} {v}", "Positive for {gene} {v}"]},
    ("biomarker", "any"): {"A": ["Presence of a {gene} alteration", "Any {gene} alteration detected"],
                           "B": ["{gene}-positive tumor", "Tumor with {gene} abnormality"]},
    ("prior_lines", "<="): {"A": ["No more than {n} prior lines of systemic therapy", "At most {n} prior systemic regimens"],
                            "B": ["Up to {n} previous treatment lines", "Received {n} or fewer prior therapies"]},
    ("prior_lines", "<=0"): {"A": ["No prior systemic therapy for advanced disease"], "B": ["Treatment-naive"]},
    ("prior_lines", ">="): {"A": ["At least {n} prior line of systemic therapy"],
                            "B": ["Previously treated with {n} or more lines"]},
    ("lab", "<="): {"A": ["{lab} ≤ {x} {unit}", "{lab} no higher than {x} {unit}"],
                    "B": ["Adequate organ function: {lab} at most {x} {unit}", "{lab} below {x} {unit}"]},
    ("lab", ">="): {"A": ["{lab} ≥ {x} {unit}", "{lab} at least {x} {unit}"],
                    "B": ["{lab} of {x} {unit} or higher", "{lab} above {x} {unit}"]},
    ("brain_mets", "has"): {"A": ["Untreated brain metastases", "Active CNS metastases"],
                            "B": ["Known CNS involvement not yet treated", "Symptomatic brain lesions"]},
}


def _g(x):
    return f"{x:g}"


def render_line(c: Criterion, bank: str, rng: random.Random) -> str:
    key = (c.field, c.op)
    if c.field == "biomarker":
        key = ("biomarker", "variants" if c.value else "any")
    if c.field == "prior_lines" and c.op == "<=" and c.value[0] == 0:
        key = ("prior_lines", "<=0")
    tpl = rng.choice(T[key][bank])
    kw = {}
    if c.field in ("age", "ecog") and c.op == "between":
        kw = {"a": _g(c.value[0]), "b": _g(c.value[1])}
    elif c.field in ("age", "ecog"):
        kw = {"a": _g(c.value[0]), "b": _g(c.value[0])}
    elif c.field == "cancer":
        kw = {"name": CANCER_TEXT[c.value[0]]}
    elif c.field == "biomarker":
        kw = {"gene": c.name, "v": " or ".join(c.value)}
    elif c.field == "prior_lines":
        kw = {"n": _g(c.value[0])}
    elif c.field == "lab":
        kw = {"lab": LAB_NAME[bank][c.name], "x": _g(c.value[0]), "unit": LAB_UNIT[c.name]}
    return tpl.format(**kw)


def render_trial(criteria: list[Criterion], bank: str, rng: random.Random) -> str:
    inc = [render_line(c, bank, rng) for c in criteria if c.kind == "inclusion"]
    exc = [render_line(c, bank, rng) for c in criteria if c.kind == "exclusion"]
    out = ["Inclusion Criteria:"] + [f"- {x}" for x in inc]
    if exc:
        out += ["Exclusion Criteria:"] + [f"- {x}" for x in exc]
    return "\n".join(out)


def make_trials(n: int, seed: int):
    rng = random.Random(seed)
    trials = []
    for i in range(n):
        crit = make_criteria(rng)
        trials.append({"id": f"SYN-{i:04d}", "gold": crit,
                       "text_A": render_trial(crit, "A", rng), "text_B": render_trial(crit, "B", rng)})
    return trials


def make_patients(n: int, seed: int):
    rng = random.Random(seed)
    return [make_patient(rng, i) for i in range(n)]
