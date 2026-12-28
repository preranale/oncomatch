"""LLM criterion extractor with a strict gate between the model and the matcher.

The model proposes ONE structured criterion for a line (or says it can't). Code then checks:
  * the JSON fits the schema (known field, allowed operator, sane value ranges),
  * the model says it is confident,
  * everything it claims is GROUNDED in the line: the evidence quote is a real substring, every number,
    gene and variant it outputs actually appears in the text.
Anything that fails the gate becomes an abstention (`unparsed`, which forces human review).
So a hallucinated value cannot reach the matcher; what the gate cannot catch is a *misreading* of real text,
and that is measured by hand-labelling (see README).
"""
from __future__ import annotations

import json
import re

from .extract import _COHORT, _WORDNUM, KNOWN_GENES, LABS, normalize
from .realdata import split_criteria
from .schema import Criterion
from .synth import CANCER_TEXT

MAX_LLM_LINE = 400

FIELD_OPS = {
    "age": {">=", "<=", ">", "<", "between"},
    "ecog": {">=", "<=", "between", "=="},
    "prior_lines": {">=", "<=", ">", "<", "=="},
    "lab": {">=", "<=", ">", "<"},
    "stage": {"==", ">=", "<="},
    "cancer": {"=="},
    "biomarker": {"has"},
    "brain_mets": {"has"},
}
RANGES = {"age": (0, 120), "ecog": (0, 4), "prior_lines": (0, 20), "stage": (1, 4), "lab": (0, 100000)}
CANCER_SURFACE = {"NSCLC": r"nsclc|non-?small|lung", "breast": r"breast", "melanoma": r"melanoma",
                  "colorectal": r"colorectal|colon|rectal|rectum|\bcrc\b"}
ALIASES = {"exon 19 deletion": r"exon\s*19\s*del|19\s*del|ex19del", "exon 20 insertion": r"exon\s*20\s*ins|20\s*ins",
           "fusion": r"fusion|rearrang", "amplification": r"amplif", "skipping": r"skipping"}
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_NUM = re.compile(r"\d+(?:\.\d+)?")

PROMPT = """You convert ONE line of a clinical-trial eligibility criterion into one structured condition, or refuse.
Being wrong is much worse than refusing: when unsure, refuse.

Section: {kind}
Line: {line}

Allowed fields and operators:
- age: ">=", "<=", ">", "<", "between"; value in years, e.g. [18] or [18, 75]
- ecog: ">=", "<=", "between", "=="; value 0-4, e.g. [1] or [0, 1]
- prior_lines: number of prior systemic treatment LINES; ">=", "<=", ">", "<", "=="; value e.g. [2]. "treatment naive" = "<=" [0]
- lab: name is "creatinine" (mg/dL), "anc" (10^9/L) or "platelets" (10^9/L); ">=", "<=", ">", "<"; only when the line gives the value in exactly that unit
- stage: cancer stage 1-4; "==" [4] for stage IV, ">=" [3] for stage III or IV
- cancer: "==" with value ["NSCLC"], ["breast"], ["colorectal"] or ["melanoma"] (exactly one)
- biomarker: "has"; name = gene symbol (e.g. "KRAS"); value = list of variants written as in the line, e.g. ["G12C"], ["exon 19 deletion"]; empty list [] means any mutation/alteration of that gene
- brain_mets: "has"; value [true]

How the line is used: an Inclusion line is a requirement; an Exclusion line triggers exclusion. Output the condition the line is about, never its negation.
Refuse (field null) when ANY of these is true:
- the line offers alternatives you cannot express exactly (A or B cancer, mutation A or fusion B, several genes)
- it concerns a subgroup, cohort, phase, arm, or a specific drug/treatment rather than the patient's own status
- it is conditional ("if", "unless", "except", "provided"), or has an exception, qualifier or extra requirement you would have to drop
- it is about toxicity grades, adverse events, washout periods, time windows, or "regardless of"
- a lab is relative to ULN, is creatinine clearance, or is in another unit
- it is negated or "wild-type/negative/absence of"
- an Exclusion line is phrased as a requirement ("must have", "no more than", "at most", "no prior"), or an Inclusion line is phrased as an exclusion: the section and wording disagree
- the line is a header, a fragment, or does not state a checkable patient fact
- the field is not in the list above

Reply with JSON only:
{{"field": <field or null>, "op": <operator>, "value": [<values>], "name": <gene or lab name or "">, "evidence": <exact words copied from the line that justify it>, "confident": <true/false>, "reason": <short>}}

Examples (invented, for format only):
Inclusion: "Adults aged 21 years or older" -> {{"field":"age","op":">=","value":[21],"name":"","evidence":"aged 21 years or older","confident":true,"reason":"minimum age"}}
Inclusion: "ECOG performance status of 0 to 2" -> {{"field":"ecog","op":"between","value":[0,2],"name":"","evidence":"ECOG performance status of 0 to 2","confident":true,"reason":"range"}}
Exclusion: "Received more than 3 prior chemotherapy regimens" -> {{"field":"prior_lines","op":">","value":[3],"name":"","evidence":"more than 3 prior chemotherapy regimens","confident":true,"reason":"exclusion triggered by >3 lines"}}
Inclusion: "Documented BRAF V600E mutation" -> {{"field":"biomarker","op":"has","value":["V600E"],"name":"BRAF","evidence":"BRAF V600E mutation","confident":true,"reason":"single variant"}}
Exclusion: "Active symptomatic brain metastases" -> {{"field":"brain_mets","op":"has","value":[true],"name":"","evidence":"brain metastases","confident":true,"reason":"exclusion if brain mets"}}
Inclusion: "Breast or ovarian cancer" -> {{"field":null,"reason":"two cancer types (alternatives)"}}
Inclusion: "Prior treatment with an EGFR inhibitor" -> {{"field":null,"reason":"names a drug class, not a count of lines"}}
Inclusion: "Bilirubin <= 1.5 x ULN" -> {{"field":null,"reason":"relative to ULN and not a supported lab"}}
Exclusion: "No more than 2 prior lines of therapy" -> {{"field":null,"reason":"requirement wording under Exclusion"}}
Inclusion: "Cohort B: patients with KRAS G12C" -> {{"field":null,"reason":"cohort-specific"}}
"""


def build_prompt(kind: str, line: str) -> str:
    return PROMPT.format(kind=kind.capitalize(), line=line)


def parse_json(text: str):
    """The first JSON object in the model's reply (tolerates code fences and chatter), or None."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for m in re.finditer(r"\{", t):
        depth = 0
        for i in range(m.start(), len(t)):
            depth += (t[i] == "{") - (t[i] == "}")
            if depth == 0:
                try:
                    obj = json.loads(t[m.start():i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    break
    return None


def _numbers_in(text: str):
    out = {float(x) for x in _NUM.findall(text)}
    out |= {float(v) for w, v in _WORDNUM.items() if re.search(rf"\b{w}\b", text)}
    if re.search(r"\bzero\b|\bnaive\b|\bno prior\b|\bnone\b|\bnever\b|\bany prior\b", text):
        out.add(0.0)
    for w, v in _ROMAN.items():
        if re.search(rf"\b{w}\b", text) and "stage" in text:
            out.add(float(v))
    return out


def validate(kind: str, line: str, obj):
    """(Criterion, "") if the model output passes the gate, else (None, reason)."""
    if not isinstance(obj, dict):
        return None, "not a JSON object"
    field = obj.get("field")
    if field in (None, "", "null"):
        return None, f"model refused: {str(obj.get('reason', ''))[:80]}"
    if obj.get("confident") is not True:
        return None, "model not confident"
    if field not in FIELD_OPS:
        return None, f"unknown field {field!r}"
    op, name = obj.get("op"), str(obj.get("name") or "")
    if op not in FIELD_OPS[field]:
        return None, f"operator {op!r} not allowed for {field}"
    raw = obj.get("value")
    if not isinstance(raw, list):
        return None, "value is not a list"
    text = normalize(line)
    t = text.lower()
    evidence = re.sub(r"\s+", " ", normalize(str(obj.get("evidence", "")))).lower().strip()
    if len(evidence) < 3 or evidence not in t:
        return None, "evidence is not a quote from the line"

    def mk(value, nm=""):
        return Criterion(kind, field, op, tuple(value), nm, source=line), ""

    if field == "brain_mets":
        if raw != [True] or not re.search(r"brain|cns|central nervous|intracranial|cerebral", t):
            return None, "brain_mets not grounded"
        return mk((True,))
    if field == "cancer":
        if len(raw) != 1 or raw[0] not in CANCER_TEXT or not re.search(CANCER_SURFACE[raw[0]], t):
            return None, "cancer type not grounded"
        return mk(raw)
    if field == "biomarker":
        gene = name.upper()
        if gene not in KNOWN_GENES or not re.search(rf"\b{re.escape(gene)}\b", text, re.I):
            return None, "gene not grounded"
        if not all(isinstance(v, str) and v.strip() for v in raw):
            return None, "variants must be strings"
        for v in raw:
            pat = ALIASES.get(v.lower(), re.escape(v.lower()))
            if not re.search(pat, t):
                return None, f"variant {v!r} not in the line"
        if not raw and not re.search(r"mutat|alterat|variant", t):
            return None, "'any alteration' not grounded"
        return mk(tuple(raw), gene)
    # numeric fields
    try:
        nums = [float(x) for x in raw]
    except (TypeError, ValueError):
        return None, "values are not numbers"
    if len(nums) != (2 if op == "between" else 1):
        return None, "wrong number of values"
    if op == "between" and nums[0] > nums[1]:
        return None, "between bounds out of order"
    lo, hi = RANGES[field]
    if any(not lo <= x <= hi for x in nums):
        return None, "value out of range"
    if field == "lab":
        if name not in LABS:
            return None, "unsupported lab"
        if re.search(r"\buln\b|upper limit|clearance|crcl|\bgfr\b|x\s*uln|× ?uln", t):
            return None, "lab is relative to ULN or a clearance"
        unit_ok = re.search(r"mg/dl", t) if name == "creatinine" else re.search(r"10\^9|10⁹|10e9", t)
        if not unit_ok:
            return None, "lab unit not the schema unit"
    else:
        name = ""
    seen = _numbers_in(t)
    if any(x not in seen for x in nums):
        return None, "number not found in the line"
    return mk(nums, name)


class LLMExtractor:
    """Same idea as Extractor.extract(text), but each line goes through an LLM and then the gate."""
    name = "llm-extractor"

    def __init__(self, client):
        self.client, self.log = client, []

    def parse(self, kind: str, line: str):
        """(Criterion | None, reason). Cheap code guards first, so we do not spend calls on hopeless lines."""
        text = normalize(line)
        if len(text) > MAX_LLM_LINE:
            return None, "line too long"
        if text.endswith(":") or _COHORT.search(text):
            return None, "header or cohort-specific"
        reply = self.client.complete(build_prompt(kind, text))
        c, why = validate(kind, line, parse_json(reply))
        self.log.append({"kind": kind, "line": line, "reply": reply, "accepted": c is not None, "reason": why})
        return c, why

    def extract(self, text: str) -> list[Criterion]:
        out = []
        for kind, line in split_criteria(text):
            c, _ = self.parse(kind, line)
            out.append(c or Criterion(kind, "unparsed", "?", source=line))
        return out


class HybridExtractor:
    """Rule parser first (cheap, 5% wrong on held-out real lines); the LLM only sees lines the rules abstained on."""
    name = "hybrid-extractor"

    def __init__(self, rules, llm: LLMExtractor):
        self.rules, self.llm = rules, llm

    def parse(self, kind: str, line: str):
        from .realdata import analyse_line
        c = analyse_line(self.rules, kind, line)["criterion"]
        if c is not None:
            return c, "rules"
        c, why = self.llm.parse(kind, line)
        return c, ("llm" if c else why)

    def extract(self, text: str) -> list[Criterion]:
        out = []
        for kind, line in split_criteria(text):
            c, _ = self.parse(kind, line)
            out.append(c or Criterion(kind, "unparsed", "?", source=line))
        return out
