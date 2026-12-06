"""Tool cache + replay (spec 3.1), rate limiting, transient-error retry.

* One JSON file per key under TOOL_CACHE/{tool}/{h[:2]}/{h}.json, written atomically (temp + link/rename).
  No SQLite / diskcache on network storage. First writer wins; later writers read the winner's file.
* What is cached: the full serialized ToolOutput the agent loop receives (so the exact formatted text,
  including snippet ids = call_id, is reproduced on a hit) plus the formatted text for reference.
* Transient failures (HTTP 429/5xx, timeouts, MCP exceptions, S2 "no data" bodies) are retried with
  exponential backoff + jitter and are NEVER cached. Legit empty results / genuinely unreachable pages are cached.
"""
import asyncio
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from . import config as C
from .io_utils import atomic_write_text, now_iso, sha256, to_jsonable

TRANSIENT_RE = re.compile(
    r"429|too many requests|rate.?limit|quota|timed? ?out|timeout|temporarily|unavailable|502|503|504|"
    r"bad gateway|connection|reset by peer|insufficient|402|payment|server error|500 internal|overloaded",
    re.I,
)


class ToolInfraError(RuntimeError):
    """A tool kept failing for infrastructure reasons after all retries (never shown to the agent)."""


# ------------------------------------------------------------------ rate limiting
class TokenBucket:
    def __init__(self, rate_per_s: float, burst: float = 1.0):
        self.rate = max(rate_per_s, 1e-6)
        self.capacity = max(burst, 1.0)
        self.tokens = 1.0
        self.t = time.monotonic()
        self.lock = asyncio.Lock()

    def penalize(self, seconds: float):
        """Shared backoff: after a 429 every caller of this backend waits (AIMD-style), not just the failed one."""
        self.t = max(self.t, time.monotonic()) + seconds
        self.tokens = min(self.tokens, 0.0)

    async def acquire(self):
        async with self.lock:
            while True:
                now = time.monotonic()
                if now < self.t:  # penalized
                    await asyncio.sleep(self.t - now)
                    continue
                self.tokens = min(self.capacity, self.tokens + (now - self.t) * self.rate)
                self.t = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                await asyncio.sleep((1 - self.tokens) / self.rate)


_BUCKETS: Dict[str, TokenBucket] = {}


def bucket(name: str) -> TokenBucket:
    if name not in _BUCKETS:
        _BUCKETS[name] = TokenBucket(C.GLOBAL_RATE[name] / max(C.N_JOBS, 1), burst=C.RATE_BURST.get(name, 1))
    return _BUCKETS[name]


# ------------------------------------------------------------------ key normalization
def norm_arg(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def make_key(tool: str, backend: str, content: str, params: Dict[str, Any], extra: Optional[Dict] = None):
    material = {"tool": tool, "backend": backend, "content": norm_arg(content),
                "params": sorted((str(k).lower(), norm_arg(str(v))) for k, v in (params or {}).items())}
    if extra:
        material["extra"] = extra
    return sha256(json.dumps(material, sort_keys=True)), material


def cache_path(tool: str, h: str) -> Path:
    return C.TOOL_CACHE / tool / h[:2] / f"{h}.json"


# ------------------------------------------------------------------ classification of live results
def classify(tool_kind: str, out: Any) -> Tuple[bool, str]:
    """Return (cacheable_legit_result, reason). False -> transient, retry."""
    err = (getattr(out, "error", "") or "")
    raw = getattr(out, "raw_output", None)
    if tool_kind == "s2":
        if isinstance(raw, dict) and isinstance(raw.get("data"), list) and not raw.get("error"):
            return True, "ok" if not err else "legit_empty"
        return False, f"s2_bad_body: err={err[:200]} raw_keys={list(raw.keys()) if isinstance(raw, dict) else type(raw)} " \
                      f"msg={str((raw or {}).get('message', (raw or {}).get('error', '')))[:200] if isinstance(raw, dict) else ''}"
    if tool_kind == "serper":
        if isinstance(raw, dict) and isinstance(raw.get("organic"), list) and not raw.get("error"):
            return True, "ok" if not err else "legit_empty"
        return False, f"serper_bad_body: err={err[:200]} raw={str(raw)[:200]}"
    if tool_kind == "browse":
        if err:  # chain stop_on_error: Jina tool or reader agent raised
            return False, f"browse_chain_error: {err[:300]}"
        tos = (raw or {}).get("tool_outputs") or []
        if tos:
            agent_out = tos[-1]
            a_err = getattr(agent_out, "error", None) if not isinstance(agent_out, dict) else agent_out.get("error")
            if a_err:
                return False, f"reader_agent_error: {str(a_err)[:300]}"
            jina = tos[0]
            docs = getattr(jina, "documents", None) if not isinstance(jina, dict) else jina.get("documents")
            for d in docs or []:
                derr = getattr(d, "error", None) if not isinstance(d, dict) else d.get("error")
                if derr and TRANSIENT_RE.search(str(derr)):
                    return False, f"jina_transient: {str(derr)[:300]}"
                if derr:
                    return True, f"legit_unreachable: {str(derr)[:300]}"
        return True, "ok"
    return True, "ok"


# ------------------------------------------------------------------ cache with single-flight
class ToolCache:
    def __init__(self):
        self._inflight: Dict[str, asyncio.Future] = {}
        self.stats = {"hits": 0, "misses": 0, "transient_errors": 0}

    def load(self, tool: str, h: str) -> Optional[dict]:
        p = cache_path(tool, h)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def store(self, tool: str, h: str, entry: dict) -> dict:
        p = cache_path(tool, h)
        ok = atomic_write_text(p, json.dumps(to_jsonable(entry), ensure_ascii=False), overwrite=False)
        if not ok:  # someone else won the race: use theirs so every run sees identical text
            other = self.load(tool, h)
            if other is not None:
                return other
        return entry

    async def get_or_call(self, tool: str, h: str, material: dict, live: Callable[[], Awaitable[Any]],
                          kind: str, bucket_names, provenance: dict) -> Tuple[dict, dict]:
        """Returns (entry, info). entry["output"] is the serialized ToolOutput."""
        e = self.load(tool, h)
        if e is not None:
            self.stats["hits"] += 1
            return e, {"cache_hit": True, "live_tries": 0, "errors": []}
        if h in self._inflight:
            e = await asyncio.shield(self._inflight[h])
            self.stats["hits"] += 1
            return e, {"cache_hit": True, "coalesced": True, "live_tries": 0, "errors": []}
        fut = asyncio.get_running_loop().create_future()
        self._inflight[h] = fut
        try:
            e, info = await self._live(tool, h, material, live, kind, bucket_names, provenance)
            fut.set_result(e)
            return e, info
        except BaseException as ex:
            fut.set_exception(ex)
            fut.exception()  # mark retrieved
            raise
        finally:
            self._inflight.pop(h, None)

    async def _live(self, tool, h, material, live, kind, bucket_names, provenance):
        errors = []
        delay = C.TOOL_RETRY["base_delay"]
        for attempt in range(1, C.TOOL_RETRY["max_tries"] + 1):
            for b in bucket_names:
                await bucket(b).acquire()
            t0 = time.time()
            try:
                out = await live()
                ok, reason = classify(kind, out)
            except Exception as ex:  # MCP raise mode / network
                out, ok, reason = None, False, f"exception: {type(ex).__name__}: {str(ex)[:300]}"
            if ok:
                self.stats["misses"] += 1
                entry = {"key_material": material, "key": h, "created": now_iso(), "live_runtime_s": time.time() - t0,
                         "classify": reason, "output_class": type(out).__name__, "output": to_jsonable(out),
                         "provenance": provenance, "transient_errors_before_success": errors}
                entry = self.store(tool, h, entry)
                return entry, {"cache_hit": False, "live_tries": attempt, "errors": errors}
            self.stats["transient_errors"] += 1
            errors.append({"try": attempt, "t": now_iso(), "reason": reason})
            if re.search(r"429|too many|rate", reason, re.I):
                for b in bucket_names:
                    bucket(b).penalize(5.0)
            await asyncio.sleep(min(delay, C.TOOL_RETRY["max_delay"]) * (0.5 + random.random()))
            delay *= 2
        raise ToolInfraError(f"{tool} failed after {len(errors)} tries: {errors[-1]['reason'] if errors else ''}")
