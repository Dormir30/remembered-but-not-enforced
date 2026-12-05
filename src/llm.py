"""Strictly offline response-cache client. It never reads credentials or uses HTTP.

Cache keys and returned content match the original supplied client. The original
online source is retained as non-importable reference/online_client.py.txt.
"""
import hashlib, json, os, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "results" / "cache"
CACHE_ZIP = ROOT / "cache" / "response_cache.zip"
COST_FILE = ROOT / "results" / "cost_ledger.jsonl"

class BudgetExceeded(Exception):
    pass

class OfflineCacheMiss(RuntimeError):
    pass

class LLMClient:
    def __init__(self, concurrency=16, timeout=120.0):
        self.calls = 0
        self.cache_hits = 0
        self.spent = sum(json.loads(l).get("cost", 0.0)
                         for l in COST_FILE.read_text(encoding="utf-8").splitlines()) if COST_FILE.exists() else 0.0
        self.archive = zipfile.ZipFile(CACHE_ZIP) if CACHE_ZIP.exists() else None

    @staticmethod
    def _key(model, messages, temperature, max_tokens, seed):
        blob = json.dumps({"m": model, "msg": messages, "t": temperature,
                           "mt": max_tokens, "s": seed}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    async def chat(self, model, messages, temperature=0.0, max_tokens=400, seed=7, tag=""):
        key = self._key(model, messages, temperature, max_tokens, seed)
        path = CACHE_DIR / (key + ".json")
        try:
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
            elif self.archive is not None:
                result = json.loads(self.archive.read("cache/" + key + ".json"))
            else:
                raise KeyError(key)
        except (KeyError, OSError, json.JSONDecodeError) as exc:
            raise OfflineCacheMiss("No cached response for " + key + "; network access is disabled") from exc
        self.cache_hits += 1
        return result["content"]

    async def aclose(self):
        if self.archive is not None:
            self.archive.close()

_GLOBAL = None
def get_client():
    global _GLOBAL
    if _GLOBAL is None:
        _GLOBAL = LLMClient()
    return _GLOBAL
