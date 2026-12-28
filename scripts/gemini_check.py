"""Check your Gemini key works and find a model you can use.   Usage:

    export GEMINI_API_KEY="your-key"
    python scripts/gemini_check.py                      # tries newer Flash models until one answers
    GEMINI_MODEL=gemini-3.5-flash python scripts/gemini_check.py   # test one specific model
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from oncomatch.llm import GeminiClient, LLMError, list_models  # noqa: E402

key = os.environ.get("GEMINI_API_KEY", "")
if not key:
    sys.exit("GEMINI_API_KEY is not set in this terminal. Run:  export GEMINI_API_KEY=\"your-key\"")
try:
    names = list_models(key)
except Exception as e:  # noqa: BLE001
    sys.exit(f"Could not list models ({e}). Check the key was copied completely.")


def rank(n):
    v = re.search(r"gemini-(\d+(?:\.\d+)?)-flash", n)
    return (-(float(v.group(1)) if v else 0), "lite" in n, "preview" in n, n)


flash = [n for n in names if re.search(r"gemini-\d+(?:\.\d+)?-flash", n)
         and not re.search(r"image|live|tts|embed|omni|audio|native|thinking|exp", n)]
flash.sort(key=rank)
want = os.environ.get("GEMINI_MODEL")
candidates = [want] if want else flash
if not candidates:
    sys.exit("No usable Flash model in your list. Paste the model list to Claude.")
print(f"{len(names)} models available. Trying: {', '.join(candidates[:8])}\n")

for m in candidates[:8]:
    try:
        c = GeminiClient(api_key=key, model=m, cache_path="", max_retries=1)
        out = c.complete('Reply with exactly this JSON and nothing else: {"ok": true}').strip()
    except LLMError as e:
        print(f"  {m}: FAILED  {str(e)[:110].replace(chr(10), ' ')}")
        continue
    print(f"  {m}: works. reply: {out[:60]}")
    print("\nNow run this line:\n")
    print(f'export GEMINI_MODEL="{m}"')
    break
else:
    sys.exit("\nNone of those worked. Paste this output to Claude.")
