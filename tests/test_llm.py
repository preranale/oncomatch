import io
import json
import urllib.error

import pytest

from oncomatch.extract import Extractor
from oncomatch.llm import FakeClient, GeminiClient, LLMError
from oncomatch.llm_extract import HybridExtractor, LLMExtractor, build_prompt, parse_json, validate
from oncomatch.match import ELIGIBLE, INELIGIBLE, REVIEW, match

from test_oncomatch import patient


def ok(**kw):
    d = {"field": "age", "op": ">=", "value": [18], "name": "", "evidence": "18 years", "confident": True, "reason": "x"}
    d.update(kw)
    return d


# ------------------------------------------------------------------ JSON handling
def test_parse_json_tolerates_fences_and_chatter():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    assert parse_json("no json here") is None
    assert parse_json("[1, 2]") is None


# ------------------------------------------------------------------ the gate
def test_valid_outputs_pass_for_each_field():
    cases = [
        ("inclusion", "Age ≥ 18 years", ok(evidence="age ≥ 18 years")),
        ("inclusion", "ECOG performance status 0 or 1", ok(field="ecog", op="between", value=[0, 1], evidence="ECOG performance status 0 or 1")),
        ("exclusion", "Received more than two prior regimens", ok(field="prior_lines", op=">", value=[2], evidence="more than two prior regimens")),
        ("inclusion", "Treatment naive", ok(field="prior_lines", op="<=", value=[0], evidence="Treatment naive")),
        ("inclusion", "Documented KRAS G12C mutation", ok(field="biomarker", op="has", value=["G12C"], name="KRAS", evidence="KRAS G12C mutation")),
        ("inclusion", "Any BRAF mutation", ok(field="biomarker", op="has", value=[], name="BRAF", evidence="BRAF mutation")),
        ("inclusion", "Stage IV disease", ok(field="stage", op="==", value=[4], evidence="Stage IV")),
        ("inclusion", "Confirmed breast cancer", ok(field="cancer", op="==", value=["breast"], evidence="breast cancer")),
        ("exclusion", "Active brain metastases", ok(field="brain_mets", op="has", value=[True], evidence="brain metastases")),
        ("inclusion", "Platelets ≥ 100 x 10^9/L", ok(field="lab", op=">=", value=[100], name="platelets", evidence="Platelets ≥ 100")),
    ]
    for kind, line, obj in cases:
        c, why = validate(kind, line, obj)
        assert c is not None, (line, why)
        assert c.kind == kind and c.source == line


@pytest.mark.parametrize("line,obj", [
    ("Age ≥ 18 years", ok(value=[21], evidence="Age ≥ 18 years")),                       # hallucinated number
    ("Age ≥ 18 years", ok(evidence="adults only")),                                       # evidence not in the line
    ("Age ≥ 18 years", ok(confident=False)),
    ("Age ≥ 18 years", ok(confident="yes")),                                              # must be literally true
    ("Age ≥ 18 years", ok(op="has")),                                                     # operator not allowed
    ("Age ≥ 18 years", ok(field="height")),                                               # unknown field
    ("Age ≥ 18 years", ok(value=[180], evidence="Age ≥ 18")),                             # out of range
    ("Age 18-75 years", ok(op="between", value=[75, 18], evidence="18-75 years")),        # unordered
    ("Age ≥ 18 years", ok(value="18")),                                                   # not a list
    ("Age ≥ 18 years", {"field": None, "reason": "header"}),                              # refusal
    ("EGFR mutation", ok(field="biomarker", op="has", value=[], name="KRAS", evidence="EGFR mutation")),   # gene not in line
    ("KRAS mutation", ok(field="biomarker", op="has", value=["G12C"], name="KRAS", evidence="KRAS mutation")),  # variant invented
    ("KRAS wild-type", ok(field="biomarker", op="has", value=[], name="KRAS", evidence="KRAS wild-type")),     # 'any alteration' ungrounded
    ("Lung cancer", ok(field="cancer", op="==", value=["breast"], evidence="Lung cancer")),                    # cancer not in line
    ("Lung cancer", ok(field="cancer", op="==", value=["lung"], evidence="Lung cancer")),                      # not an allowed value
    ("Serum creatinine ≤ 1.5 × ULN", ok(field="lab", op="<=", value=[1.5], name="creatinine", evidence="creatinine ≤ 1.5")),
    ("Creatinine ≤ 130 µmol/L", ok(field="lab", op="<=", value=[130], name="creatinine", evidence="Creatinine ≤ 130")),
    ("ANC ≥ 1.5 × 109/L", ok(field="lab", op=">=", value=[1.5], name="anc", evidence="ANC ≥ 1.5")),            # flattened exponent
    ("Brain metastases", ok(field="brain_mets", op="has", value=[False], evidence="Brain metastases")),
    ("Healthy lungs", ok(field="brain_mets", op="has", value=[True], evidence="Healthy lungs")),               # no brain/CNS words
])
def test_gate_rejects(line, obj):
    c, why = validate("inclusion", line, obj)
    assert c is None and why


def test_lab_with_correct_units_passes():
    c, _ = validate("inclusion", "Serum creatinine ≤ 1.5 mg/dL", ok(field="lab", op="<=", value=[1.5], name="creatinine", evidence="creatinine ≤ 1.5 mg/dl"))
    assert c is not None and c.name == "creatinine"


def test_prompt_contains_line_and_section():
    p = build_prompt("exclusion", "Known EGFR T790M")
    assert "Section: Exclusion" in p and "Known EGFR T790M" in p and "Refuse" in p


# ------------------------------------------------------------------ extractor with a fake model
def responder(prompt):
    prompt = prompt.split("Line: ", 1)[1].split("\n", 1)[0]  # only the line under test, not the prompt's own examples
    if "Age ≥ 18" in prompt:
        return json.dumps(ok(evidence="Age ≥ 18 years"))
    if "KRAS G12C" in prompt:
        return "```json\n" + json.dumps(ok(field="biomarker", op="has", value=["G12C"], name="KRAS", evidence="KRAS G12C")) + "\n```"
    if "hallucinate" in prompt:
        return json.dumps(ok(value=[99], evidence="hallucinate"))
    return json.dumps({"field": None, "reason": "no"})


TEXT = "Inclusion Criteria:\n* Age ≥ 18 years\n* KRAS G12C mutation\n* Likes to hallucinate 5 times\n* Cohort B: patients with KRAS G12C\nExclusion Criteria:\n* Some other thing"


def test_llm_extractor_end_to_end_with_abstentions():
    client = FakeClient(responder)
    crit = LLMExtractor(client).extract(TEXT)
    assert [c.field for c in crit] == ["age", "biomarker", "unparsed", "unparsed", "unparsed"]
    assert [c.kind for c in crit][-1] == "exclusion"
    assert len(client.prompts) == 4  # the cohort line never reached the model


def test_long_lines_and_headers_never_call_the_model():
    client = FakeClient(responder)
    ex = LLMExtractor(client)
    assert ex.parse("inclusion", "x" * 500)[0] is None
    assert ex.parse("inclusion", "Patients must meet the following:")[0] is None
    assert client.prompts == []


def test_hybrid_uses_rules_first_and_llm_only_for_the_rest():
    client = FakeClient(responder)
    h = HybridExtractor(Extractor(), LLMExtractor(client))
    c, src = h.parse("inclusion", "ECOG performance status 0 or 1")
    assert src == "rules" and c.field == "ecog" and client.prompts == []


class AbstainingRules:
    class clf:
        @staticmethod
        def predict(line):
            return "unparsed", 0.0


def test_hybrid_falls_through_to_llm_when_rules_abstain():
    client = FakeClient(responder)
    c, src = HybridExtractor(AbstainingRules(), LLMExtractor(client)).parse("inclusion", "Age ≥ 18 years")
    assert src == "llm" and c.field == "age" and len(client.prompts) == 1
    c, src = HybridExtractor(AbstainingRules(), LLMExtractor(client)).parse("inclusion", "Something odd")
    assert c is None and src.startswith("model refused")


def test_llm_criteria_flow_into_the_matcher_and_unparsed_forces_review():
    crit = LLMExtractor(FakeClient(responder)).extract("Inclusion Criteria:\n* Age ≥ 18 years\n* KRAS G12C mutation")
    assert match(crit, patient(biomarkers={"KRAS": "G12C"}))[0] == ELIGIBLE
    assert match(crit, patient(biomarkers={"KRAS": "negative"}))[0] == INELIGIBLE
    assert match(crit, patient(biomarkers={}))[0] == REVIEW          # untested -> unknown, not negative
    unparsed = LLMExtractor(FakeClient(responder)).extract("Inclusion Criteria:\n* Age ≥ 18 years\n* Some odd rule")
    assert match(unparsed, patient())[0] == REVIEW


# ------------------------------------------------------------------ Gemini client (no network: fake opener)
class Resp:
    def __init__(self, payload):
        self.b = json.dumps(payload).encode()

    def read(self):
        return self.b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def reply(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}], "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3}}


def http_error(code, body=""):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(body.encode()))


def make_client(tmp_path, script, **kw):
    calls, sleeps = [], []

    def opener(req, timeout=0):
        calls.append(json.loads(req.data.decode()))
        step = script[min(len(calls) - 1, len(script) - 1)]
        if isinstance(step, Exception):
            raise step
        return Resp(step)

    c = GeminiClient(api_key="k", model="m", rpm=600, cache_path=str(tmp_path / "cache.jsonl"), opener=opener, sleep=sleeps.append, **kw)
    return c, calls, sleeps


def test_client_needs_key_and_model(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError):
        GeminiClient(model="m")
    with pytest.raises(LLMError):
        GeminiClient(api_key="k", model="")


def test_client_returns_text_counts_tokens_and_caches_on_disk(tmp_path):
    c, calls, _ = make_client(tmp_path, [reply("hello")])
    assert c.complete("p") == "hello" and c.complete("p") == "hello"
    assert len(calls) == 1 and c.calls == 1 and c.cache_hits == 1 and c.tokens_in == 10
    assert calls[0]["generationConfig"]["temperature"] == 0
    c2, calls2, _ = make_client(tmp_path, [reply("other")])   # a new run reads the cache file
    assert c2.complete("p") == "hello" and calls2 == []


def test_client_retries_after_rate_limit_and_honours_retry_delay(tmp_path):
    c, calls, sleeps = make_client(tmp_path, [http_error(429, "Please retry in 7.2s."), reply("ok")])
    assert c.complete("p") == "ok" and len(calls) == 2
    assert any(abs(s - 8.2) < 1e-6 for s in sleeps)


def test_client_drops_json_mode_if_rejected(tmp_path):
    c, calls, _ = make_client(tmp_path, [http_error(400, "no json mode"), reply("ok")])
    assert c.complete("p") == "ok"
    assert "responseMimeType" in calls[0]["generationConfig"] and "responseMimeType" not in calls[1]["generationConfig"]


def test_client_gives_up_cleanly_on_auth_errors(tmp_path):
    c, _, _ = make_client(tmp_path, [http_error(403, "API key not valid")])
    with pytest.raises(LLMError, match="403"):
        c.complete("p")


def test_blocked_or_empty_answer_becomes_a_refusal_not_a_crash(tmp_path):
    c, _, _ = make_client(tmp_path, [{"candidates": []}])
    assert json.loads(c.complete("p"))["field"] is None
