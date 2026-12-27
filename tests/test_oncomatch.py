import pytest

from oncomatch import evals
from oncomatch.extract import Extractor, keyword_field, training_lines
from oncomatch.match import ELIGIBLE, INELIGIBLE, REVIEW, keyword_baseline, match
from oncomatch.schema import FAIL, MET, NOT_MET, OK, UNKNOWN, Criterion, condition, verdict
from oncomatch.synth import make_patients, make_trials, mask_patient
import random


@pytest.fixture(scope="module")
def world():
    return evals.world()


@pytest.fixture(scope="module")
def ex():
    return Extractor()


def patient(**kw):
    p = {"id": "T", "age": 60.0, "sex": "F", "cancer": "NSCLC", "stage": 4.0, "ecog": 1.0, "prior_lines": 1.0,
         "brain_mets": False, "labs": {"creatinine": 1.0, "anc": 3.0, "platelets": 200.0},
         "biomarkers": {"EGFR": "L858R", "KRAS": "negative"}}
    p.update(kw)
    return p


def test_not_tested_is_unknown_not_negative():
    c = Criterion("inclusion", "biomarker", "has", ("G12C",), "KRAS")
    assert condition(c, patient()) == NOT_MET
    assert condition(c, patient(biomarkers={})) == UNKNOWN


def test_exclusion_flips_the_verdict():
    c = Criterion("exclusion", "brain_mets", "has", (True,))
    assert verdict(c, patient(brain_mets=True)) == FAIL
    assert verdict(c, patient(brain_mets=False)) == OK
    assert verdict(c, patient(brain_mets=None)) == UNKNOWN


def test_definite_failure_beats_unknown_and_unknown_blocks_eligible():
    inc_fail = Criterion("inclusion", "age", ">=", (80.0,))
    unk = Criterion("inclusion", "ecog", "<=", (1.0,))
    assert match([inc_fail, unk], patient(ecog=None))[0] == INELIGIBLE
    assert match([unk], patient(ecog=None))[0] == REVIEW
    assert match([unk], patient())[0] == ELIGIBLE


def test_masking_never_hides_core_fields():
    rng = random.Random(0)
    for p in make_patients(200, 1):
        m = mask_patient(p, rng, rate=3.0)
        assert all(m[k] is not None for k in ("age", "sex", "cancer", "stage"))


def test_masking_cannot_create_a_wrong_answer(world):
    """If criteria are right, ELIGIBLE/INELIGIBLE on a masked record must equal the answer on the full record."""
    trials, patients, masked = world
    for t in trials:
        for p, m in zip(patients, masked):
            full, _ = match(t["gold"], p)
            part, _ = match(t["gold"], m)
            if part in (ELIGIBLE, INELIGIBLE):
                assert part == full
            else:
                assert part == REVIEW


def test_field_classifier_beats_keywords_on_unseen_wording(ex):
    X, y = training_lines("B", 100, 77)
    ml = sum(ex.clf.predict(x)[0] == t for x, t in zip(X, y)) / len(y)
    kw = sum(keyword_field(x) == t for x, t in zip(X, y)) / len(y)
    assert ml > kw and ml > 0.9


def test_garbage_line_becomes_unparsed_and_forces_review(ex):
    text = "Inclusion Criteria:\n- Patients with melanoma\n- Willing to eat purple bananas daily"
    crit = ex.extract(text)
    assert any(c.field == "unparsed" for c in crit)
    assert match(crit, patient(cancer="melanoma"))[0] == REVIEW


def test_extraction_has_no_silent_errors_and_abstains_more_on_unseen_wording(world, ex):
    trials, _, _ = world
    r = evals.extraction_report(ex, trials)
    assert r["A"]["criterion_recall"] > 0.99
    assert r["B"]["silent_error_rate"] <= 0.01
    assert r["B"]["unparsed_rate"] > r["A"]["unparsed_rate"]


def test_end_to_end_is_safer_than_keyword_baseline(world):
    res = evals.run()
    m = res["matching"]
    ml = m["ml-extracted (bank B) + masked records"]
    kw = m["keyword baseline (bank B text), masked records"]
    assert ml["false_eligible_rate"] <= 0.02
    assert ml["wrongly_ruled_out"] == 0
    assert kw["false_eligible_rate"] > 0.5
    assert ml["eligible_surfaced_recall"] >= 0.99


def test_trial_generation_is_deterministic():
    a, b = make_trials(10, 3), make_trials(10, 3)
    assert [t["text_B"] for t in a] == [t["text_B"] for t in b]
