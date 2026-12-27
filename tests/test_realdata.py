from oncomatch.extract import Extractor
from oncomatch.realdata import label_sample, profile, split_criteria, summary

TEXT = """Inclusion Criteria:

* Histologically- or cytologically-proven non-small cell lung cancer deemed to be locally advanced/unresectable
or metastatic as per AJCC version 9, who has not received prior therapy.
* Must have tumor lesions amenable to repeated biopsy.
- ECOG performance status 0-1

Exclusion criteria:
1. Untreated brain metastases
2) Active infection
"""


def test_split_handles_bullets_wrapped_lines_and_sections():
    got = split_criteria(TEXT)
    assert [k for k, _ in got] == ["inclusion"] * 3 + ["exclusion"] * 2
    assert "or metastatic as per AJCC" in got[0][1]            # wrapped line was joined
    assert got[3][1] == "Untreated brain metastases"
    assert not any(l.startswith(("*", "-", "1.")) for _, l in got)


def test_split_without_headers_defaults_to_inclusion():
    assert split_criteria("Age 18 or older\nECOG 0-1") == [("inclusion", "Age 18 or older"), ("inclusion", "ECOG 0-1")]


def test_profile_and_sample_run_end_to_end():
    ex = Extractor()
    trials = [{"nct_id": f"NCT{i}", "eligibility": TEXT} for i in range(5)]
    rows = profile(trials, ex)
    s = summary(rows)
    assert s["lines"] == 25 and s["parsed"] + s["abstained"] == 25
    sample = label_sample(rows, n_parsed=5, n_abstained=5, seed=1)
    assert 0 < len(sample) <= 10
