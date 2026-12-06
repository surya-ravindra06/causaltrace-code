"""Gemini Developer API Batch Mode transport for the judge (2026-12-01, full run).

judge.call(prompt) -> Batcher.submit(): the request is queued, written together with other queued requests to a
JSONL file, uploaded (Files API) and run as one batch job; the caller simply awaits its result. The request body is
the same as the online judge's (one user message, temperature 0, JSON mime type for claims, nothing else), so
llm_stage's semantics are unchanged: a "retry" is the same request sent again (it lands in a later batch).

Everything is persisted under DATA/judge_batch/<store>/batches/ so a crashed or requeued scorer never pays twice:
  <bid>.requests.jsonl   exactly what was uploaded ({"key", "request"} per line)
  <bid>.meta.json        batch/file names, keys, token estimate, state history
  <bid>.results.jsonl    the raw output file as downloaded
Replay: key = sha256(model, request body)[:32] + "-" + n, where n counts earlier identical requests in this process.
After a restart the same call sequence yields the same keys: finished results are reused, in-flight batches are
re-attached (never re-submitted).
"""
import asyncio
import hashlib
import json
import os
import time
import traceback
import uuid

from .. import config as C
from ..io_utils import atomic_write_json, atomic_write_text, now_iso

OK_STATE = "JOB_STATE_SUCCEEDED"
BAD_STATES = {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
TRANSIENT_STATUS = {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED", "ABORTED", "UNKNOWN"}
TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}


def _log(msg):
    print(f"[batch {now_iso()[:19]}] {msg}", flush=True)


def parse_response(resp: dict):
    """Raw REST GenerateContentResponse (camelCase) -> (visible text, normalized usage). Thought parts excluded."""
    text = ""
    cands = resp.get("candidates") or []
    if cands:
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    um = resp.get("usageMetadata") or {}
    usage = {"prompt_tokens": um.get("promptTokenCount"), "completion_tokens": um.get("candidatesTokenCount"),
             "thoughts_tokens": um.get("thoughtsTokenCount"), "total_tokens": um.get("totalTokenCount"), "raw": um}
    return text.strip(), usage


def _state_name(s):
    return getattr(s, "name", None) or str(s)


def _is_transient(err) -> bool:
    if not isinstance(err, dict):
        return True
    return err.get("code") in TRANSIENT_CODES or str(err.get("status", "")).upper() in TRANSIENT_STATUS


class Batcher:
    def __init__(self):
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                                   http_options=types.HttpOptions(timeout=600_000))
        J = C.JUDGE
        self.dir = C.DATA / "judge_batch" / J["batch_store"] / "batches"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.replay = {}      # key -> entry, loaded from earlier results files (consumed on first use)
        self.waiters = {}     # key -> [Future]
        self.pending = {}     # key -> {"body", "tok", "t"}  queued, not yet uploaded
        self.inflight = {}    # bid -> meta
        self.key_batch = {}   # key -> bid while in flight
        self.occ = {}         # request hash -> occurrences so far
        self.max_tokens = J["batch_max_inflight_tokens"]
        self.last_429 = 0.0
        self.last_enqueue = 0.0
        self.stats = {"submitted_batches": 0, "ok_lines": 0, "error_lines": 0, "replayed": 0}
        self._task = None
        self._load()

    # ------------------------------------------------------------------ persistence
    def _meta_path(self, bid):
        return self.dir / f"{bid}.meta.json"

    def _save_meta(self, meta):
        atomic_write_json(self._meta_path(meta["bid"]), {k: v for k, v in meta.items() if k != "last_poll"})

    def _load(self):
        n_inflight = 0
        for mp in sorted(self.dir.glob("*.meta.json")):
            meta = json.loads(mp.read_text())
            rp = self.dir / f"{meta['bid']}.results.jsonl"
            if rp.exists():
                for line in rp.read_text().splitlines():
                    if not line.strip():
                        continue
                    o = json.loads(line)
                    if "response" in o and not o.get("error"):
                        self.replay[o["key"]] = {"line": o, "bid": meta["bid"], "name": meta.get("name")}
            elif meta.get("name") and meta.get("state") not in BAD_STATES and meta.get("state") != OK_STATE:
                self.inflight[meta["bid"]] = meta
                for k in meta["keys"]:
                    self.key_batch[k] = meta["bid"]
                n_inflight += 1
        _log(f"store {self.dir}: {len(self.replay)} finished results, {n_inflight} batches re-attached")

    # ------------------------------------------------------------------ public
    async def submit(self, prompt: str, json_mode: bool) -> dict:
        from .judge import JudgeInfraError
        cfg = {"temperature": C.JUDGE["temperature"]}
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generation_config": cfg}
        h = hashlib.sha256(json.dumps([C.JUDGE["model"], body], sort_keys=True).encode()).hexdigest()[:32]
        n = self.occ.get(h, 0)
        self.occ[h] = n + 1
        key = f"{h}-{n}"
        req_record = {"provider": "gemini-batch", "model": C.JUDGE["model"], "contents": body["contents"],
                      "config": cfg, "batch_key": key}
        t0, errors = time.time(), []
        while True:
            entry = self.replay.pop(key, None)
            if entry is not None:
                self.stats["replayed"] += 1
                break
            fut = asyncio.get_running_loop().create_future()
            self.waiters.setdefault(key, []).append(fut)
            if key not in self.key_batch and key not in self.pending:
                self.pending[key] = {"body": body, "tok": len(prompt) // 4 + 64, "t": time.time()}
                self.last_enqueue = time.time()
            self._ensure_task()
            kind, payload = await fut
            if kind == "ok":
                entry = payload
                break
            errors.append({"try": len(errors) + 1, "t": now_iso(), "error": payload["error"],
                           "transient": payload["transient"], "batch": payload.get("bid")})
            if not payload["transient"] or len(errors) >= C.JUDGE["batch_max_tries"]:
                raise JudgeInfraError(f"batch judge failed ({len(errors)} tries): {payload['error']}")
        text, usage = parse_response(entry["line"]["response"])
        return {"text": text, "request": req_record, "response": entry["line"]["response"], "usage": usage,
                "latency_s": time.time() - t0, "t": now_iso(), "transient_errors": errors,
                "batch": {"bid": entry["bid"], "name": entry["name"], "key": key}}

    # ------------------------------------------------------------------ background loop
    def _ensure_task(self):
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._loop())

    async def _loop(self):  # runs for the life of the event loop (asyncio.run cancels it at the end)
        while True:
            try:
                await self._maybe_flush()
                await self._poll()
            except asyncio.CancelledError:
                raise
            except Exception as ex:
                _log(f"loop error (will retry): {type(ex).__name__}: {str(ex)[:300]}\n{traceback.format_exc()[-800:]}")
            await asyncio.sleep(5)

    def _resolve(self, key, outcome):
        self.key_batch.pop(key, None)
        for f in self.waiters.pop(key, []):
            if not f.done():
                f.set_result(outcome)

    async def _maybe_flush(self):
        if not self.pending:
            return
        J, now = C.JUDGE, time.time()
        oldest = min(v["t"] for v in self.pending.values())
        ptok = sum(v["tok"] for v in self.pending.values())
        used = sum(m["tok_est"] for m in self.inflight.values())
        # adaptive in-flight token budget: grow x1.5 (at most every 10 min, none within 30 min of a 429) while work is
        # waiting for budget; a 429 on create halves it (see below)
        if (used + ptok > self.max_tokens and self.max_tokens < J["batch_inflight_tokens_cap"]
                and now - self.last_429 > 1800 and now - getattr(self, "last_grow", 0) > 600):
            self.max_tokens = min(J["batch_inflight_tokens_cap"], int(self.max_tokens * 1.5))
            self.last_grow = now
            _log(f"in-flight token budget -> {self.max_tokens:,}")
        if not (now - self.last_enqueue >= J["batch_idle_s"] or now - oldest >= J["batch_max_wait_s"]
                or ptok >= self.max_tokens or len(self.pending) >= J["batch_max_requests"]):
            return
        room = self.max_tokens - used
        keys, tok = [], 0
        for k, v in sorted(self.pending.items(), key=lambda kv: kv[1]["t"]):
            if keys and (tok + v["tok"] > room or len(keys) >= J["batch_max_requests"]):
                break
            if not keys and v["tok"] > room and self.inflight:
                return  # wait for in-flight batches to free token budget
            keys.append(k)
            tok += v["tok"]
        if not keys:
            return
        bid = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + uuid.uuid4().hex[:6]
        rpath = self.dir / f"{bid}.requests.jsonl"
        atomic_write_text(rpath, "".join(json.dumps({"key": k, "request": self.pending[k]["body"]}) + "\n" for k in keys))
        meta = {"bid": bid, "created": now_iso(), "model": J["model"], "n": len(keys), "tok_est": tok, "keys": keys,
                "state": "uploading", "history": [[now_iso(), "uploading"]], "name": None, "file": None}
        self._save_meta(meta)
        try:
            f = await asyncio.to_thread(self.client.files.upload, file=str(rpath),
                                        config=self.types.UploadFileConfig(display_name=bid, mime_type="jsonl"))
            meta["file"] = f.name
            j = await asyncio.to_thread(self.client.batches.create, model=J["model"], src=f.name,
                                        config={"display_name": f"ct_{bid}"})
        except Exception as ex:
            msg = f"{type(ex).__name__}: {str(ex)[:400]}"
            code = getattr(ex, "code", None) or getattr(ex, "status_code", None)
            meta["state"] = "create_failed"
            meta["history"].append([now_iso(), "create_failed", msg])
            self._save_meta(meta)
            if code == 429 or "RESOURCE_EXHAUSTED" in msg:
                self.max_tokens = max(100_000, int(min(self.max_tokens, tok) * 0.5))
                self.last_429 = time.time()
                _log(f"create 429 -> in-flight token budget now {self.max_tokens:,}: {msg}")
            else:
                _log(f"create failed (retrying later): {msg}")
            await asyncio.sleep(30)
            return
        meta["name"] = j.name
        meta["state"] = _state_name(j.state)
        meta["history"].append([now_iso(), meta["state"]])
        self._save_meta(meta)
        for k in keys:
            self.pending.pop(k, None)
            self.key_batch[k] = bid
        self.inflight[bid] = meta
        self.stats["submitted_batches"] += 1
        _log(f"submitted {bid} ({j.name}): {len(keys)} requests, ~{tok:,} tokens; in flight {len(self.inflight)} "
             f"batches; queued {len(self.pending)}")

    async def _poll(self):
        now = time.time()
        for bid, meta in list(self.inflight.items()):
            if now - meta.get("last_poll", 0) < C.JUDGE["batch_poll_s"]:
                continue
            meta["last_poll"] = now
            j = await asyncio.to_thread(self.client.batches.get, name=meta["name"])
            state = _state_name(j.state)
            if state != meta["state"]:
                meta["state"] = state
                meta["history"].append([now_iso(), state])
                self._save_meta(meta)
            if state == OK_STATE:
                fname = j.dest.file_name if j.dest is not None else None
                if not fname:
                    raise RuntimeError(f"{bid}: succeeded without an output file ({j.dest})")
                data = await asyncio.to_thread(self.client.files.download, file=fname)
                text = data.decode() if isinstance(data, (bytes, bytearray)) else str(data)
                atomic_write_text(self.dir / f"{bid}.results.jsonl", text)
                meta["result_file"] = fname
                self._save_meta(meta)
                self._ingest(text, meta)
                del self.inflight[bid]
            elif state in BAD_STATES:
                err = {"status": state, "message": str(getattr(j, "error", None))[:300]}
                for k in meta["keys"]:
                    self._resolve(k, ("error", {"error": f"batch {state}: {err['message']}", "transient": True,
                                                "bid": bid}))
                del self.inflight[bid]
                _log(f"{bid} ended {state}; its {len(meta['keys'])} requests will be re-queued")

    def _ingest(self, text, meta):
        seen, ok, bad = set(), 0, 0
        for line in text.splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            k = o.get("key")
            seen.add(k)
            if "response" in o and not o.get("error"):
                ok += 1
                self._resolve(k, ("ok", {"line": o, "bid": meta["bid"], "name": meta["name"]}))
            else:
                bad += 1
                err = o.get("error") or {"message": "no response"}
                self._resolve(k, ("error", {"error": json.dumps(err)[:500], "transient": _is_transient(err),
                                            "bid": meta["bid"]}))
        missing = [k for k in meta["keys"] if k not in seen]
        for k in missing:
            self._resolve(k, ("error", {"error": "missing from batch output", "transient": True, "bid": meta["bid"]}))
        self.stats["ok_lines"] += ok
        self.stats["error_lines"] += bad + len(missing)
        _log(f"{meta['bid']} done: ok={ok} error={bad} missing={len(missing)}; in flight {len(self.inflight) - 1} "
             f"batches; queued {len(self.pending)}")


_BATCHER = None


def batcher() -> Batcher:
    global _BATCHER
    if _BATCHER is None:
        _BATCHER = Batcher()
    return _BATCHER
