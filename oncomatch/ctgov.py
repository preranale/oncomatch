"""Download real eligibility text from the ClinicalTrials.gov API v2 (public, no key needed).

Standard library only. Written from the public API docs and tested here with a fake server,
NOT against the live site (it was unreachable from the build environment), so check the first
real run and report any error.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = "NCTId,BriefTitle,Condition,EligibilityCriteria"


def build_url(cond, term=None, status="RECRUITING", page_size=50, token=None, fields=FIELDS):
    params = {"query.cond": cond, "filter.overallStatus": status, "pageSize": page_size, "format": "json"}
    if term:
        params["query.term"] = term
    if fields:
        params["fields"] = fields
    if token:
        params["pageToken"] = token
    return BASE + "?" + urllib.parse.urlencode(params)


def parse_study(study: dict):
    """Pull the four things we need. Returns None if the study has no eligibility text."""
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    text = ps.get("eligibilityModule", {}).get("eligibilityCriteria")
    if not text or not ident.get("nctId"):
        return None
    return {"nct_id": ident["nctId"], "title": ident.get("briefTitle", ""),
            "conditions": ps.get("conditionsModule", {}).get("conditions", []), "eligibility": text}


def _get_json(url, opener, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "oncomatch-research/0.1"})
    with opener(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch(cond, n=40, term=None, status="RECRUITING", opener=urllib.request.urlopen, sleep=0.3):
    """Return up to n parsed studies for a condition, following page tokens."""
    out, seen, token, fields = [], set(), None, FIELDS
    while len(out) < n:
        url = build_url(cond, term, status, page_size=min(50, n), token=token, fields=fields)
        try:
            data = _get_json(url, opener)
        except urllib.error.HTTPError as e:
            if e.code == 400 and fields:  # field-name problem: retry asking for full records
                fields = None
                continue
            raise
        for s in data.get("studies", []):
            rec = parse_study(s)
            if rec and rec["nct_id"] not in seen:
                seen.add(rec["nct_id"])
                out.append(rec)
                if len(out) >= n:
                    break
        token = data.get("nextPageToken") or data.get("pageToken")
        if not token or not data.get("studies"):
            break
        time.sleep(sleep)
    return out
