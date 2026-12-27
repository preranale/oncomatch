import io
import json
import urllib.error

from oncomatch.ctgov import build_url, fetch, parse_study


def study(nct, text="Inclusion Criteria:\n- Age 18 or older"):
    return {"protocolSection": {"identificationModule": {"nctId": nct, "briefTitle": "T " + nct},
                                "conditionsModule": {"conditions": ["Melanoma"]},
                                "eligibilityModule": {"eligibilityCriteria": text}}}


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def fake_opener(pages, calls):
    it = iter(pages)

    def opener(req, timeout=30):
        calls.append(req.full_url)
        return Resp(json.dumps(next(it)).encode())
    return opener


def test_build_url_has_the_documented_parameters():
    u = build_url("melanoma", term="mutation", token="abc")
    for part in ["query.cond=melanoma", "filter.overallStatus=RECRUITING", "pageSize=", "query.term=mutation", "pageToken=abc"]:
        assert part in u


def test_parse_study_skips_records_without_eligibility_text():
    assert parse_study(study("NCT1"))["nct_id"] == "NCT1"
    assert parse_study({"protocolSection": {"identificationModule": {"nctId": "NCT2"}}}) is None


def test_fetch_follows_page_tokens_dedupes_and_stops_at_n():
    calls = []
    pages = [{"studies": [study("NCT1"), study("NCT2")], "nextPageToken": "t2"},
             {"studies": [study("NCT2"), study("NCT3"), study("NCT4")]}]
    got = fetch("melanoma", n=3, opener=fake_opener(pages, calls), sleep=0)
    assert [g["nct_id"] for g in got] == ["NCT1", "NCT2", "NCT3"]
    assert len(calls) == 2 and "pageToken=t2" in calls[1]


def test_fetch_retries_without_fields_on_400():
    calls = []

    def opener(req, timeout=30):
        calls.append(req.full_url)
        if "fields=" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, None)
        return Resp(json.dumps({"studies": [study("NCT9")]}).encode())
    got = fetch("melanoma", n=1, opener=opener, sleep=0)
    assert got[0]["nct_id"] == "NCT9" and "fields=" not in calls[-1]
