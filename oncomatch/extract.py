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
# Design rule: when in doubt, ABSTAIN. A wrong parse is far more costly than an abstention.

KNOWN_GENES = set(GENES) | {"PIK3CA", "ROS1", "MET", "RET", "NRAS", "HRAS", "NTRK", "BRCA1", "BRCA2", "ERBB2",
                            "FGFR1", "FGFR2", "FGFR3", "IDH1", "IDH2", "KIT", "PDGFRA", "TP53", "STK11", "KEAP1"}
_UNITS = re.compile(r"10\^\d+\s*/\s*\w+")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_COHORT = re.compile(r"\b(cohort|module|expansion|part\s*\d|phase\s*(?:i{1,3}|[123])\b|arm\s*[a-z0-9])", re.I)
_CANCER_WORDS = re.compile(r"\b(nsclc|lung|breast|colorectal|colon|rectal|rectum|melanoma|hcc|hepatocellular|"
                           r"pancrea\w*|pdac|prostate|ovarian|gastric|bladder|renal)\b", re.I)
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_GROUP = {"nsclc": "lung", "lung": "lung", "colon": "colorectal", "colorectal": "colorectal", "rectal": "colorectal",
          "rectum": "colorectal", "hcc": "liver", "hepatocellular": "liver", "pdac": "pancreas"}
MAX_LINE = 300


def _cancer_groups(t: str):
    """Distinct cancer types named in a line ('lung' and 'NSCLC' count once). More than one -> an OR we cannot model."""
    return {_GROUP.get(w.lower(), w.lower()[:6]) for w in _CANCER_WORDS.findall(t)}


def normalize(line: str) -> str:
    t = re.sub(r"\\(.)", r"\1", line)  # markdown escapes: \> \< \[ \*
    t = t.replace(">/=", "≥").replace("</=", "≤").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", t).strip()


def _nums(text: str):
    return [float(x) for x in _NUM.findall(_UNITS.sub("", text))]


def _direction(t: str, strict: bool):
    """Operator implied by the wording, or None. strict=True keeps < and > exclusive."""
    if re.search(r"≤|<=|\bat most\b|\bno more than\b|\bnot more than\b|\bup to\b|\bor (?:less|fewer|younger|lower)\b|"
                 r"\bno higher than\b|\bmaximum\b", t):
        return "<="
    if re.search(r"≥|>=|\bat least\b|\bminimum\b|\bor (?:older|more|higher|greater)\b|\d\+|\bnot less than\b", t):
        return ">="
    if re.search(r"<|\bunder\b|\bbelow\b|\bless than\b|\bfewer than\b|\byounger than\b", t):
        return "<" if strict else "<="
    if re.search(r">|\bmore than\b|\bgreater than\b|\bolder than\b|\bover\b|\babove\b", t):
        return ">" if strict else ">="
    return None


def _one_number(t: str):
    n = _nums(t)
    return n[0] if len(n) == 1 else None


def _genes_in(text: str):
    return {g for g in KNOWN_GENES if re.search(rf"\b{g}\b", text)}


def parse_line(kind: str, field: str, line: str):
    """Structured criterion for one line, or None (abstain)."""
    text = normalize(line)
    t = text.lower()
    if len(text) > MAX_LINE or text.endswith(":") or _COHORT.search(text):
        return None
    mk = lambda *a, **k: Criterion(kind, *a, source=line, **k)

    if field == "age":
        if not re.search(r"\b(age|aged|years?|old|older)\b", t):
            return None
        t = re.sub(r"\([^)]*\)", " ", t)  # parenthetical asides ("patients between 70-75 will be discussed") are not the rule
        both = re.search(r"(?:≥|>=|at least)\s*(\d+).*?(?:≤|<=|at most|no more than)\s*(\d+)", t)
        if both:
            return mk("age", "between", tuple(sorted((float(both.group(1)), float(both.group(2))))))
        m = re.search(r"(\d+)\s*(?:-|–|to|through|and)\s*(\d+)", _UNITS.sub("", t))
        if m:
            return mk("age", "between", tuple(sorted((float(m.group(1)), float(m.group(2))))))
        n, op = _one_number(t), _direction(t, strict=True)
        return mk("age", op, (n,)) if (n is not None and op) else None

    if field == "ecog":
        if "ecog" not in t and "performance status" not in t:
            return None
        m = re.search(r"\b([0-4])\s*(?:-|–|to|or|and|through)\s*([0-4])\b", t)
        if m:
            return mk("ecog", "between", tuple(sorted((float(m.group(1)), float(m.group(2))))))
        n, op = _one_number(t), _direction(t, strict=False)
        return mk("ecog", op, (n,)) if (n is not None and op in ("<=", ">=")) else None

    if field == "prior_lines":
        # drug-specific, adverse-event, alternative ("A or B"), and qualified lines are not a plain count of lines
        if re.search(r"adverse|toxicit|immune|discontinu|\bor have\b|\bnaive or\b|contain|\bsince\b|eligible|"
                     r"\bregardless\b|\bwithin\b|\bfor patients\b|\bparticipants enrolled\b|enrolled in", t):
            return None
        if (_genes_in(text) or re.search(r"exon|mutation|\bor\s*$|\bfor (?:locally advanced|advanced|metastatic)[^.;]*\b(?:nsclc|melanoma|breast|colorectal|cancer|stage)\b|fluoro|platin|"
                                         r"irinotecan|\bincluding\b|\bminimum\b|\bmonths?\b|\bresponse\b", t)):
            return None  # a subgroup, a treatment setting, a drug class or a duration is attached: not a plain count
        if re.search(r"\bno prior (?:treatment|therapy) with\b|\bprior treatment with\b", t):
            return None  # names a drug, not 'any systemic therapy'
        if kind == "exclusion" and (re.search(r"\bnaive\b|\bno prior\b", t) or _direction(t, True) in ("<=", "<")):
            return None  # 'no more than N lines' inside an exclusion list is mis-sectioned/inverted: do not guess
        if re.search(r"\bnaive\b|\bno prior (?:systemic|anticancer|therapy|treatment)", t) and not _nums(t):
            return mk("prior_lines", "<=", (0.0,))
        m = re.search(r"(\d+|one|two|three|four|five)\*?\s*(or fewer|or more|or less)?\s*(?:prior|previous|previously)?\s*"
                      r"(?:systemic\s+|anticancer\s+|treatment\s+|chemotherapy\s+|chemo\s+)?(?:lines?|regimens?|therapies|therapy)\b", t)
        if not m:
            return None
        n = float(_WORDNUM.get(m.group(1), m.group(1)))
        before = t[:m.start()]
        if m.group(2) == "or fewer" or m.group(2) == "or less":
            op = "<="
        elif m.group(2) == "or more":
            op = ">="
        else:
            op = _direction(before + " " + t[m.start():m.start() + 1], strict=True)
            if op is None and re.search(r"\bmore than\s*$", before):
                op = ">"
        return mk("prior_lines", op, (n,)) if op else None

    if field == "lab":
        if re.search(r"\buln\b|upper limit|clearance|crcl|\bgfr\b", t):
            return None
        name = ("creatinine" if "creatinine" in t else "platelets" if "platelet" in t
                else "anc" if ("neutrophil" in t or re.search(r"\banc\b", t)) else None)
        n, op = _one_number(t), _direction(t, strict=False)
        return mk("lab", op, (n,), name) if (name and n is not None and op in ("<=", ">=")) else None

    if field == "cancer":
        if kind != "inclusion" or _genes_in(text) or re.search(r"\d", t):
            return None
        if re.search(r"\b(other|another|second|secondary|contralateral|except|excluding|outside|history|healthy|in situ|"
                     r"prior|previous|stage|cohort|advanced|metastatic|locally|unresectable|recurrent|without|therapy|"
                     r"treatment)\b|non-?melanoma", t):
            return None
        if len(_cancer_groups(t)) > 1 or re.search(r"\band/or\b|nodal|\bnodes?\b|oligo|\ber\b|\ber\+|pgr|\bpr\b|hormone|receptor|"
                                                   r"triple|metasta|documented|\bwith\b\s*:|\bmultiple\b|exclud|lesion|at least|surg|undergoing|resection", t):
            return None
        found = []
        for code, name in CANCER_TEXT.items():
            if name in t or (code == "NSCLC" and "nsclc" in t) or (code == "colorectal" and "colon" in t):
                found.append(code)
        return mk("cancer", "==", (found[0],)) if len(found) == 1 else None

    if field == "stage":
        if not re.search(r"\bstage\b", t) or _CANCER_WORDS.search(t) or _genes_in(text):
            return None
        if re.search(r"\b(prior|previous|previously|received|treated|treatment|therapy|after|following|node|nodal)\b|\bcn\d", t):
            return None
        if re.search(r"heart|cardi|valv|nyha|ejection|angina|hypertens|association|class\b|stage [a-d]\b|stage c|chronic|kidney|ckd", t):
            return None  # 'Stage C or D' heart failure, kidney stage, NYHA class... are not cancer stage
        has3 = re.search(r"\b(iii|3)\b", t) is not None
        has4 = re.search(r"\b(iv|4)\b", t) is not None
        if has3 and has4:
            return mk("stage", ">=", (3.0,))
        return mk("stage", "==", (4.0,)) if has4 else None

    if field == "biomarker":
        genes = _genes_in(text)
        if len(genes) != 1 or _CANCER_WORDS.search(t):
            return None
        if re.search(r"\b(negative|absence|absent|wild[- ]?type|without|no|not|non)\b|-negative", t):
            return None
        if re.search(r"atypical|uncommon|rare|pacc|sensitiz|resistan|acquired|copy number", t):
            return None
        # the line is about a drug/treatment, a status, or alternatives, not 'patient carries variant X'
        if re.search(r"inhibitor|\btkis?\b|treatment|therap|regardless|irrespective|and/or|overexpress|expression|"
                     r"positive|\bstatus\b|amplif.*\bor\b|\bor\b.*(?:fusion|amplif|overexpress)|failure|progress|"
                     r"prior|previous|\bmsi\b|instability|\bfor patients\b|glioma|paediatric|pediatric|\btya\b|child", t):
            return None
        if re.search(r"\b\d+\s*del\b|\bdel\d+\b|\bins\b", t):
            return None  # shorthand variants (19del) are not captured: we would silently drop part of a variant list
        toks = set(re.findall(r"\b[A-Z]\d{2,4}[A-Z]\b", text))
        toks |= set(re.findall(r"exon \d+ (?:deletion|insertion|skipping)|fusion|amplification", t))
        if not toks and (len(text) > 90 or re.search(r"eligible|evidence|based on|result|determined|tested|tissue|blood|assay", t)):
            return None  # "any alteration" is only safe on a short, plain line; otherwise we'd be guessing
        return mk("biomarker", "has", tuple(sorted(toks)), next(iter(genes)))

    if field == "brain_mets":
        if not re.search(r"\b(brain|cns|central nervous|intracranial|cerebral)\b", t):
            return None
        if not re.search(r"metasta|lesion|involvement|disease", t):
            return None
        if re.search(r"\d|previously treated|stable|eligible|allowed|unless|except|provided|\bif\b|without|\bno\b|"
                     r"\bnot\b(?!\s+yet)|absence|negative|free of|mening|spinal|brain ?stem|defined as|\\- ", t):
            return None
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
