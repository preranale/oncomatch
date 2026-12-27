"""Turn free-text eligibility lines into structured criteria.

Two stages:
  1. an ML classifier (TF-IDF character n-grams + logistic regression) predicts which field a
     line is about, trained only on paraphrase bank A;
  2. a rule-based value parser reads the operator and numbers for that field.
If the classifier is unsure or the parser cannot read a value, the line becomes an
`unparsed` criterion, which the matcher treats as UNKNOWN (so the case goes to human review).

An LLM extractor can replace this class: it only has to implement `extract(text)`.
"""
from __future__ import annotations

import random
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .schema import Criterion
from .synth import CANCER_TEXT, GENES, LABS, make_criteria, render_line

FIELDS = ["age", "ecog", "cancer", "stage", "biomarker", "prior_lines", "lab", "brain_mets"]
CONF_MIN = 0.45


# ------------------------------------------------------------------ training data / classifiers

def training_lines(bank: str, n_trials: int, seed: int):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n_trials):
        for c in make_criteria(rng):
            X.append(render_line(c, bank, rng))
            y.append(c.field)
    return X, y


def keyword_field(line: str) -> str:
    """Hand-written keyword baseline for the field classifier."""
    t = line.lower()
    rules = [("ecog", "ecog"), ("performance", "ecog"), ("brain", "brain_mets"), ("cns", "brain_mets"),
             ("central nervous", "brain_mets"), ("stage", "stage"), ("metastatic", "stage"),
             ("creatinine", "lab"), ("platelet", "lab"), ("neutrophil", "lab"), ("anc", "lab"),
             ("prior", "prior_lines"), ("previous", "prior_lines"), ("naive", "prior_lines"),
             ("age", "age"), ("years", "age"), ("mutation", "biomarker"), ("ngs", "biomarker"),
             ("cancer", "cancer"), ("melanoma", "cancer"), ("diagnosis", "cancer")]
    for kw, f in rules:
        if kw in t:
            return f
    return "unparsed"


class FieldClassifier:
    def __init__(self, seed: int = 0):
        X, y = training_lines("A", 400, seed)
        self.model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True),
                                   LogisticRegression(C=10, max_iter=2000))
        self.model.fit(X, y)

    def predict(self, line: str):
        p = self.model.predict_proba([line])[0]
        i = int(p.argmax())
        return self.model.classes_[i], float(p[i])


# ------------------------------------------------------------------ value parsing

_UNITS = re.compile(r"10\^\d+\s*/\s*\w+")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_GE = ["or older", "at least", "minimum", "+", "or higher", "or more", "above", "over", "≥", "greater"]
_LE = ["or less", "at most", "no more than", "up to", "or fewer", "no higher", "below", "under", "≤", "maximum"]


def _nums(text: str):
    return [float(x) for x in _NUM.findall(_UNITS.sub("", text))]


def _has(text: str, cues) -> bool:
    return any(c in text for c in cues)


def parse_line(kind: str, field: str, line: str):
    t = line.lower()
    n = _nums(line)
    mk = lambda *a, **k: Criterion(kind, *a, source=line, **k)
    if field in ("age", "ecog"):
        if len(n) >= 2:
            return mk(field, "between", tuple(sorted(n[:2])))
        if len(n) == 1:
            if _has(t, _LE):
                return mk(field, "<=", (n[0],))
            if _has(t, _GE):
                return mk(field, ">=", (n[0],))
        return None
    if field == "prior_lines":
        if not n:
            return mk(field, "<=", (0.0,)) if ("naive" in t or re.search(r"\bno prior\b", t)) else None
        if _has(t, ["at least", "or more"]):
            return mk(field, ">=", (n[0],))
        if _has(t, _LE):
            return mk(field, "<=", (n[0],))
        return None
    if field == "lab":
        name = ("creatinine" if "creatinine" in t else "platelets" if "platelet" in t
                else "anc" if ("neutrophil" in t or re.search(r"\banc\b", t)) else None)
        if name is None or len(n) != 1:
            return None
        if _has(t, _LE):
            return mk("lab", "<=", (n[0],), name)
        if _has(t, _GE):
            return mk("lab", ">=", (n[0],), name)
        return None
    if field == "cancer":
        for code, text in CANCER_TEXT.items():
            if text in t or (code == "NSCLC" and "nsclc" in t) or (code == "colorectal" and "colon" in t):
                return mk("cancer", "==", (code,))
        return None
    if field == "stage":
        has3 = re.search(r"\b(iii|3)\b", t) is not None
        has4 = re.search(r"\b(iv|4)\b", t) is not None
        if has3 and has4:
            return mk("stage", ">=", (3.0,))
        if has4:
            return mk("stage", "==", (4.0,))
        return None
    if field == "biomarker":
        gene = next((g for g in GENES if re.search(rf"\b{g}\b", line)), None)
        if gene is None:
            return None
        found = tuple(sorted(v for v in GENES[gene] if v.lower() in t))
        return mk("biomarker", "has", found, gene)
    if field == "brain_mets":
        return mk("brain_mets", "has", (True,))
    return None


class Extractor:
    name = "ml-extractor"

    def __init__(self, seed: int = 0):
        self.clf = FieldClassifier(seed)

    def extract(self, text: str) -> list[Criterion]:
        kind, out = "inclusion", []
        for raw in text.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            low = raw.lower()
            if low.startswith("inclusion"):
                kind = "inclusion"
                continue
            if low.startswith("exclusion"):
                kind = "exclusion"
                continue
            line = raw.lstrip("-• ").strip()
            field, conf = self.clf.predict(line)
            c = parse_line(kind, field, line) if conf >= CONF_MIN else None
            out.append(c or Criterion(kind, "unparsed", "?", source=line))
        return out
