"""Gemini judge. Every request/response is returned raw for storage.

provider="vertex" (default): Vertex AI via google-genai with Application Default Credentials
    (genai.Client(vertexai=True, project=..., location=...)).
provider="gemini-api": Gemini Developer API (GEMINI_API_KEY), online calls via google-genai.
provider="gemini-batch": Gemini Developer API Batch Mode (gemini_batch.py; full run, 50% price).
provider="gemini-openai-compat": AI Studio OpenAI-compatible endpoint with GEMINI_API_KEY (earlier setup).

Request content is the same in both: one user message containing the prompt, temperature=0, no thinking/reasoning
parameter (model default); JSON output only for claim extraction.
"""
import asyncio
import os
import random
import time

from .. import config as C
from ..io_utils import now_iso
from ..toolcache import TRANSIENT_RE, bucket

_client = None
TRANSIENT_CODES = (408, 429, 500, 502, 503, 504)


def client():
    global _client
    if _client is None:
        if C.JUDGE["provider"] == "vertex":
            from google import genai
            from google.genai import types
            _client = genai.Client(vertexai=True, project=C.JUDGE["vertex_project"],
                                   location=C.JUDGE["vertex_location"],
                                   http_options=types.HttpOptions(timeout=240_000))
        elif C.JUDGE["provider"] == "gemini-api":
            from google import genai
            from google.genai import types
            _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                                   http_options=types.HttpOptions(timeout=240_000))
        else:
            from openai import AsyncOpenAI
            _client = AsyncOpenAI(base_url=C.JUDGE["base_url"], api_key=os.environ["GEMINI_API_KEY"],
                                  timeout=240, max_retries=0)
    return _client


class JudgeInfraError(RuntimeError):
    pass


def _vertex_usage(um) -> dict:
    raw = um.model_dump(mode="json", exclude_none=True) if um is not None else {}
    return {"prompt_tokens": raw.get("prompt_token_count"),
            "completion_tokens": raw.get("candidates_token_count"),  # visible output
            "thoughts_tokens": raw.get("thoughts_token_count"),      # billed as output
            "total_tokens": raw.get("total_token_count"), "raw": raw}


async def _call_vertex(prompt: str, json_mode: bool):
    from google.genai import types
    cfg = {"temperature": C.JUDGE["temperature"]}
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    if C.JUDGE["provider"] == "vertex":
        req = {"provider": "vertex", "project": C.JUDGE["vertex_project"], "location": C.JUDGE["vertex_location"]}
    else:
        req = {"provider": C.JUDGE["provider"]}
    req.update({"model": C.JUDGE["model"], "contents": [{"role": "user", "parts": [{"text": prompt}]}], "config": cfg})
    r = await client().aio.models.generate_content(
        model=C.JUDGE["model"], contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
        config=types.GenerateContentConfig(**cfg))
    try:
        text = r.text or ""
    except Exception:  # no candidates / blocked
        text = ""
    return req, text.strip(), r.model_dump(mode="json", exclude_none=True), _vertex_usage(r.usage_metadata)


async def _call_openai(prompt: str, json_mode: bool):
    req = {"model": C.JUDGE["model"], "messages": [{"role": "user", "content": prompt}],
           "temperature": C.JUDGE["temperature"]}
    if C.JUDGE.get("reasoning_effort"):
        req["reasoning_effort"] = C.JUDGE["reasoning_effort"]
    if json_mode:
        req["response_format"] = {"type": "json_object"}
    r = await client().chat.completions.create(**req)
    text = (r.choices[0].message.content or "").strip()
    return req, text, r.model_dump(), (r.usage.model_dump() if r.usage else None)


async def call(prompt: str, json_mode: bool = False, max_tries: int = 12) -> dict:
    """Returns {"text", "request", "response", "usage", "latency_s", "transient_errors"}; raises JudgeInfraError."""
    if C.JUDGE["provider"] == "gemini-batch":  # queued into a batch job; retries/errors handled by the batcher
        from .gemini_batch import batcher
        return await batcher().submit(prompt, json_mode)
    fn = _call_vertex if C.JUDGE["provider"] in ("vertex", "gemini-api") else _call_openai
    errors, delay = [], 3.0
    for attempt in range(1, max_tries + 1):
        await bucket("gemini").acquire()
        t0 = time.time()
        try:
            req, text, resp, usage = await fn(prompt, json_mode)
            return {"text": text, "request": req, "response": resp, "usage": usage,
                    "latency_s": time.time() - t0, "t": now_iso(), "transient_errors": errors}
        except Exception as ex:
            msg = f"{type(ex).__name__}: {str(ex)[:500]}"
            status = getattr(ex, "status_code", None) or getattr(ex, "code", None)
            transient = status in TRANSIENT_CODES or TRANSIENT_RE.search(msg) or "Timeout" in msg
            errors.append({"try": attempt, "t": now_iso(), "error": msg, "status": status})
            if not transient:
                raise JudgeInfraError(f"non-transient judge error: {msg}")
            await asyncio.sleep(min(delay, 300) * (0.5 + random.random()))
            delay *= 2
    raise JudgeInfraError(f"judge failed after {max_tries} tries: {errors[-1]['error']}")
