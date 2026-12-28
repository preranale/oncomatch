"""Minimal LLM clients: stdlib only, with an on-disk cache so every run is reproducible and re-runs are free.

A client is any object with `complete(prompt) -> str`. Only Gemini is implemented for real use; tests use FakeClient.
The API key is read from the environment (GEMINI_API_KEY) and never written anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"


class LLMError(RuntimeError):
    pass


class FakeClient:
    """Offline stand-in: `responder(prompt) -> str`. Records prompts for assertions."""

    def __init__(self, responder):
        self.responder, self.prompts = responder, []
        self.model = "fake"

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.responder(prompt)


class GeminiClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, rpm: float | None = None,
                 cache_path: str = "data/llm_cache.jsonl", opener=None, sleep=time.sleep, max_retries: int = 6):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_MODEL", "")
        if not self.api_key:
            raise LLMError("No API key: run  export GEMINI_API_KEY=...  in this terminal first.")
        if not self.model:
            raise LLMError("No model: run  python scripts/gemini_check.py  and use the export line it prints.")
        self.min_gap = 60.0 / float(rpm or os.environ.get("GEMINI_RPM", 8))
        self.cache_path, self.opener, self.sleep, self.max_retries = cache_path, opener or urllib.request.urlopen, sleep, max_retries
        self.calls = self.cache_hits = self.tokens_in = self.tokens_out = 0
        self._last = 0.0
        self._cache = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self._cache[r["key"]] = r["text"]

    # -- cache
    def _key(self, prompt: str) -> str:
        return hashlib.sha256((self.model + "\n" + prompt).encode()).hexdigest()

    def _remember(self, key: str, text: str):
        self._cache[key] = text
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "text": text}) + "\n")

    # -- http
    def _post(self, prompt: str, json_mode: bool) -> dict:
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        req = urllib.request.Request(f"{API}/models/{self.model}:generateContent", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        with self.opener(req, timeout=120) as r:
            return json.loads(r.read().decode())

    def complete(self, prompt: str) -> str:
        key = self._key(prompt)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        json_mode, delay = True, 5.0
        for attempt in range(self.max_retries):
            wait = self.min_gap - (time.time() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.time()
            try:
                data = self._post(prompt, json_mode)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                if e.code == 400 and json_mode:
                    json_mode = False  # model/endpoint may not accept JSON mode: ask for JSON in the prompt only
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    m = re.search(r"retry in ([\d.]+)s", detail)
                    self.sleep(float(m.group(1)) + 1 if m else delay)
                    delay = min(delay * 2, 60)
                    continue
                raise LLMError(f"HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < self.max_retries - 1:
                    self.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise LLMError(f"network error: {e}") from e
            text = self._text(data)
            self.calls += 1
            use = data.get("usageMetadata", {})
            self.tokens_in += use.get("promptTokenCount", 0)
            self.tokens_out += use.get("candidatesTokenCount", 0)
            self._remember(key, text)
            return text
        raise LLMError("gave up after retries")

    @staticmethod
    def _text(data: dict) -> str:
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError, TypeError):
            # blocked or empty answer: treat as "no parse" rather than crashing a long run
            return json.dumps({"field": None, "reason": "model returned no text"})


def list_models(api_key: str, opener=urllib.request.urlopen):
    """Models this key can call generateContent on, as bare names."""
    req = urllib.request.Request(f"{API}/models?pageSize=200", headers={"x-goog-api-key": api_key})
    with opener(req, timeout=60) as r:
        data = json.loads(r.read().decode())
    return [m["name"].split("/", 1)[1] for m in data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])]
