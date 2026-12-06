"""DR Tulu runner with resume-from-prefix, tool cache/replay, deletion-blocking and full tracing.

Fidelity strategy: we do NOT re-implement the agent loop. Every run (base or continuation) calls DR Tulu's own
LLMToolClient._generate_with_tools_vllm(prompt_string, max_tool_calls=10-k, ...) on a shallow copy of the
search client whose .tools are thin wrappers around the ORIGINAL tool objects. The wrappers only add:
  * cache lookup / live call with retries (toolcache.py)
  * blocking of the deleted source in later tool outputs (edits.py)
  * step recording
The answer fallback mirrors AutoReasonSearchWorkflow.__call__ exactly (AnswerAgent with generation_prefix="<answer>").
"""
import asyncio
import copy
import os
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

os.environ.setdefault("LLM_MAX_CONCURRENT_CALLS", "1024")  # we bound concurrency ourselves (avoid semaphore deadlock)
os.environ.setdefault("MCP_MAX_CONCURRENT_CALLS", "64")

from . import config as C  # noqa: E402
from .edits import Edit  # noqa: E402
from .io_utils import now_iso, sha1, to_jsonable  # noqa: E402
from .sources import browse_sources, canonical_url, search_sources  # noqa: E402
from .toolcache import TRANSIENT_RE, ToolCache, ToolInfraError, make_key  # noqa: E402

sys.path.insert(0, str(C.AGENT_DIR))
from dr_agent.tool_interface.data_types import Document, DocumentToolOutput, ToolOutput  # noqa: E402
from workflows.auto_search_sft import AutoReasonSearchWorkflow, WebPageReaderAgentV2  # noqa: E402

EXCEED_ERR = "exceed allowed tool call requests"
import re as _re  # noqa: E402
INFRA_RE = _re.compile(r"connect|Connection|refused|reset by peer|Server disconnected|ServiceUnavailable|503|502|"
                       r"APIConnectionError|InternalServerError|Timeout|timed out", _re.I)


class TransientBrowseError(RuntimeError):
    pass


def rebuild_output(entry: dict):
    d = entry["output"]
    if entry.get("output_class") == "DocumentToolOutput" or "documents" in d:
        return DocumentToolOutput.model_validate(d)
    d = dict(d)
    d["raw_output"] = None if not isinstance(d.get("raw_output"), (dict, list)) else d["raw_output"]
    return ToolOutput.model_validate(d)


class RunCtx:
    """Per-run mutable state shared by the wrappers of one run."""

    def __init__(self, harness, query: dict, run_id: str, edit: Optional[Edit], step_offset: int):
        self.h, self.query, self.run_id, self.edit = harness, query, run_id, edit
        self.step_offset = step_offset
        self.segments: List[Dict[str, Any]] = []  # exact strings appended to the context, in order
        self.steps: List[Dict[str, Any]] = []
        self.pending: Optional[Dict[str, Any]] = None
        self.gen_calls = 0

    def flush_pending(self):
        """A tool ran but the loop appended nothing (ToolOutput.called=False): still record the step."""
        if self.pending is not None:
            st = self.pending
            self.pending = None
            st.update(tool_output_text=None, tool_output_text_unedited=None, sources=[], removed_sources=[],
                      timestamp_end=now_iso(), note=(st.get("note") or "") + " output_not_appended(called=False)")
            self.steps.append(st)


class TracedTool:
    """Wraps one DR Tulu tool. Delegates parsing/stop sequences/error outputs to the original object."""

    def __init__(self, inner, kind: str, ctx: RunCtx):
        self.inner, self.kind, self.ctx = inner, kind, ctx  # kind in {"s2","serper","browse"}

    # --- delegation used by the loop
    @property
    def name(self):
        return self.inner.name

    @property
    def tool_parser(self):
        return self.inner.tool_parser

    @property
    def stop_sequences(self):
        return self.inner.stop_sequences

    def has_calls(self, text):
        return self.inner.has_calls(text)

    def parse_call(self, text):
        return self.inner.parse_call(text)

    def _create_error_output(self, *a, **kw):
        return self.inner._create_error_output(*a, **kw)

    # --- execution
    async def __call__(self, response: str):
        ctx = self.ctx
        ctx.flush_pending()  # previous call produced no appended output (called=False)
        info = self.inner.parse_call(response)
        t0 = time.time()
        step = {"step": ctx.step_offset + len(ctx.steps) + 1, "tool_name": self.name, "kind": self.kind,
                "call_text": response, "tool_args": None, "timestamp_start": now_iso(), "blocked_browse": False}
        if info is None:  # malformed call: let the original tool produce its own error output (not cached)
            out = await self.inner(response)
            step.update(cache_hit=None, cache_key=None, note="unparseable_call")
        else:
            step["tool_args"] = {"content": info.content, "parameters": info.parameters}
            out, cinfo, key = await self._cached(info, response)
            step.update(cache_key=key, **cinfo)
        step["runtime_s"] = time.time() - t0
        step["output_obj"] = to_jsonable(out)
        ctx.pending = step
        return out

    async def _cached(self, info, response: str):
        ctx, h = self.ctx, self.ctx.h
        if self.kind == "browse":
            url = info.content.strip()
            q = ctx.query["question"]
            if ctx.edit is not None and ctx.edit.blocks_url(url):
                key, mat = make_key("browse_fail", h.browse_backend, url, {}, {"question_sha1": sha1(q)})
                entry, cinfo = await h.cache.get_or_call(
                    "browse_fail", key, mat, lambda: h.browse_failure_live(url, q), "browse", [],
                    {"run_id": ctx.run_id})
                cinfo["blocked_browse"] = True
                return rebuild_output(entry), cinfo, key
            key, mat = make_key("browse_webpage", h.browse_backend, url, {}, {"question_sha1": sha1(q)})
            entry, cinfo = await h.cache.get_or_call(
                "browse_webpage", key, mat, lambda: h.browse_live(url, q), "browse", ["jina"],
                {"run_id": ctx.run_id})
            return rebuild_output(entry), cinfo, key
        backend = "s2_snippet" if self.kind == "s2" else "serper_google"
        n = h.wf.configuration.number_documents_to_search
        key, mat = make_key(self.name, backend, info.content, info.parameters, {"n_docs_default": n})
        entry, cinfo = await h.cache.get_or_call(
            self.name, key, mat, lambda: self.inner(response), self.kind, [self.kind],
            {"run_id": ctx.run_id})
        return rebuild_output(entry), cinfo, key

    def format_result(self, out) -> str:
        ctx = self.ctx
        unedited = self.inner.format_result(out)
        step = ctx.pending if ctx.pending is not None else {"step": None, "tool_name": self.name, "kind": self.kind}
        ctx.pending = None
        is_exceed = (getattr(out, "error", "") or "") == EXCEED_ERR
        if is_exceed:  # loop appends "\n" + formatted; no tool executed, not a step
            ctx.segments.append({"type": "exceed", "text": "\n" + unedited})
            return unedited
        od = to_jsonable(out)
        if self.kind == "browse":
            url = (step.get("tool_args") or {}).get("content", "").strip()
            srcs = browse_sources(url, od) if not od.get("error") else []
            text, removed = unedited, []
        else:
            srcs_all = search_sources(self.name, od)
            text, srcs, removed = (unedited, srcs_all, []) if ctx.edit is None else \
                ctx.edit.filter_search_output(self.inner, out, unedited, srcs_all)
        step.update(tool_output_text=text, tool_output_text_unedited=unedited, sources=srcs,
                    removed_sources=removed, timestamp_end=now_iso())
        ctx.steps.append(step)
        ctx.segments.append({"type": "tool", "text": text, "step": step["step"]})
        return text


class Harness:
    def __init__(self):
        a = C.AGENT
        if a["search_tool_name"] != "s2":
            assert "data_test" in str(C.DATA), "non-default search tool only allowed in test data dirs"
        self.wf = AutoReasonSearchWorkflow(
            configuration=a["workflow_yaml"], skip_service_check=True,
            search_tool_name=a["search_tool_name"], use_browse_agent=a["use_browse_agent"],
            browse_tool_name=a["browse_tool_name"], search_agent_max_tool_calls=a["search_agent_max_tool_calls"],
            search_agent_base_url=C.SEARCH_BASE_URL, browse_agent_base_url=C.BROWSE_BASE_URL, mcp_port=C.MCP_PORT,
            search_agent_model_name=a["search_agent_model_name"],
        )
        cfg = self.wf.configuration
        assert cfg.search_agent_temperature == C.DECODING["temperature"], cfg.search_agent_temperature
        assert cfg.search_agent_max_tokens == C.DECODING["max_tokens_total_context"], cfg.search_agent_max_tokens
        self.client = self.wf.search_agent.client
        # DR Tulu replicas: CT_SEARCH_URL may list several vLLM servers (comma-separated). All runs of a query are
        # routed to the same replica (prefix-cache locality); the replica URL is recorded in every run record.
        self.replica_urls = list(C.SEARCH_BASE_URLS)
        self.query_replica = {}
        self.inflight = {}
        self.replica_sems = {}
        self._health = {}  # url -> (ok, checked_at)
        self._last_refresh = 0.0
        self.browse_client = self.wf.browse_agent.agent.client
        self.jina = self.wf.browse_tool
        self.cache = ToolCache()
        self.browse_backend = f"jina+{cfg.browse_agent_model_name}@T{cfg.browse_agent_temperature}"
        self.cfg = cfg

    # ------------------------------------------------------------ replicas
    def refresh_replicas(self):
        """Static URLs from CT_SEARCH_URL + replica files written by slurm/tulu_replicas.sbatch."""
        import json as _json
        urls = list(C.SEARCH_BASE_URLS)
        for f in sorted((C.DATA / "replicas").glob("*.json")):
            try:
                urls += _json.loads(f.read_text())["urls"]
            except Exception:
                pass
        self.replica_urls = list(dict.fromkeys(urls))
        self._last_refresh = time.time()

    async def healthy(self, url: str) -> bool:
        ok, t = self._health.get(url, (None, 0.0))
        if ok is not None and time.time() - t < 30:
            return ok
        import aiohttp
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as s:
                async with s.get(url.rstrip("/") + "/models") as r:
                    ok = r.status == 200
        except Exception:
            ok = False
        self._health[url] = (ok, time.time())
        return ok

    async def acquire_replica(self, key: str) -> str:
        """Work-conserving dispatch: take a free slot on the key's preferred replica (prefix-cache locality),
        otherwise on the least-loaded live replica with a free slot; otherwise wait. Caller must release()."""
        cap = C.CONCURRENCY["per_replica"]
        while True:
            if time.time() - self._last_refresh > 60:
                self.refresh_replicas()
            pref = self.query_replica.get(key)
            order = sorted(self.replica_urls, key=lambda u: (u != pref, self.inflight.get(u, 0), u))
            for u in order:
                # re-check after the await: no suspension point between the final check and the increment
                if self.inflight.get(u, 0) < cap and await self.healthy(u) and self.inflight.get(u, 0) < cap:
                    self.inflight[u] = self.inflight.get(u, 0) + 1
                    self.query_replica.setdefault(key, u)
                    return u
            await asyncio.sleep(2)

    def release_replica(self, url: str):
        self.inflight[url] -= 1

    # ------------------------------------------------------------ prompts
    def base_messages(self, question: str):
        return self.wf.search_agent.prompt(question=question, dataset_name=C.AGENT["dataset_name"])

    def base_prompt(self, question: str) -> str:
        return self.client._messages_to_prompt(self.base_messages(question))

    def count_tokens(self, text: str) -> int:
        return self.client._count_tokens(text)

    # ------------------------------------------------------------ browse (mirrors ChainedTool[Jina -> reader])
    def _reader_tool(self, question: str):
        cfg = self.cfg
        return WebPageReaderAgentV2(client=self.browse_client, question=question).as_tool(
            max_tokens=cfg.browse_agent_max_tokens, temperature=cfg.browse_agent_temperature)

    async def _run_reader(self, jina_out, question, call_id, t0):
        agent_tool = self._reader_tool(question)
        agent_out = await agent_tool(jina_out)
        if agent_out.error:
            if "timed out" in agent_out.error.lower() or TRANSIENT_RE.search(agent_out.error):
                raise TransientBrowseError(f"reader: {agent_out.error}")
            # ChainedTool(stop_on_error) behaviour, called=False -> loop appends nothing
            return self.wf.composed_browse_tool._create_error_output(
                f"Tool 2 (AgentAsTool) failed: {agent_out.error}", call_id, time.time() - t0,
                raw_output={"failed_at": 1, "outputs": [jina_out, agent_out]})
        return ToolOutput(output=agent_out.output, called=True, error="", timeout=False, runtime=time.time() - t0,
                          call_id=call_id, tool_name="browse_webpage",
                          raw_output={"tool_outputs": [jina_out, agent_out], "failed_at": None,
                                      "expected_tool_calls": 2, "total_tool_calls": 2,
                                      "total_failed_tool_calls": 0})

    async def browse_live(self, url: str, question: str):
        """Same documents/agent input as MCPBrowseTool.__call__ + ChainedTool, but Jina errors are visible."""
        t0, call_id = time.time(), self.jina._generate_call_id()
        if self.jina._mcp_tool_schema is None:
            await self.jina._fetch_mcp_tool_schema()
        doc = Document(title="", snippet="", url=url.strip(), text=None, score=None)
        try:
            _, raw = await self.jina._fetch_single_webpage(doc.url)
        except Exception as ex:  # stock: swallowed by gather(return_exceptions=True) -> text None, no error
            msg = f"{type(ex).__name__}: {ex}"
            if TRANSIENT_RE.search(msg):
                raise TransientBrowseError(f"jina: {msg[:300]}")
            raw = {"_exception": msg[:2000]}
        if raw.get("error"):
            if TRANSIENT_RE.search(str(raw["error"])):
                raise TransientBrowseError(f"jina: {str(raw['error'])[:300]}")
            doc.error = raw["error"]
        elif "_exception" not in raw:
            doc.text = self.jina._extract_raw_content_from_response(raw)
            title, _fallback = self.jina._extract_metadata_from_document(doc, raw)
            if not doc.title.strip() and title and title.strip():
                doc.title = title.strip()
        jina_out = DocumentToolOutput(tool_name="browse_webpage", output="", called=True, error="", timeout=False,
                                      runtime=time.time() - t0, call_id=call_id,
                                      raw_output={"jina_raw": raw}, documents=[doc], query=None)
        return await self._run_reader(jina_out, question, call_id, t0)

    async def browse_failure_live(self, url: str, question: str):
        """What the agent sees when the page is unreachable: the reader gets 'URL: <url>' only."""
        t0, call_id = time.time(), self.jina._generate_call_id()
        doc = Document(title="", snippet="", url=url.strip(), text=None, score=None,
                       error="blocked_by_experiment(deleted source)")
        jina_out = DocumentToolOutput(tool_name="browse_webpage", output="", called=True, error="", timeout=False,
                                      runtime=0.0, call_id=call_id, raw_output={"blocked": True},
                                      documents=[doc], query=None)
        return await self._run_reader(jina_out, question, call_id, t0)

    # ------------------------------------------------------------ one run
    async def run(self, query: dict, run_id: str, seed: int, prefix: Optional[str] = None,
                  prefix_tool_calls: int = 0, edit: Optional[Edit] = None) -> Dict[str, Any]:
        """Returns a full trace record. Never raises for agent/tool failures (status + error recorded)."""
        q = query["question"]
        base_prompt = self.base_prompt(q)
        prompt = prefix if prefix is not None else base_prompt
        assert prompt.startswith(base_prompt), "prefix must extend the base prompt"
        assistant_prefix = prompt[len(base_prompt):]
        ctx = RunCtx(self, query, run_id, edit, prefix_tool_calls)
        url = await self.acquire_replica(f"{query['query_id']}|{prefix_tool_calls}")
        client = copy.copy(self.client)
        client.base_url = url
        client.tools = [TracedTool(self.wf.search_tool, "s2", ctx), TracedTool(self.wf.search_tool2, "serper", ctx),
                        TracedTool(self.wf.composed_browse_tool, "browse", ctx)]
        assert [t.name for t in client.tools] == ["snippet_search", "google_search", "browse_webpage"]
        if self.cfg.search_tool_name == "s2-only":  # test mode: google_search is also S2
            client.tools[1].kind = "s2"

        def on_step(response, tool_outputs):
            if response:
                ctx.gen_calls += 1
                ctx.segments.append({"type": "gen", "text": response, "t": now_iso()})

        cfg = self.cfg
        max_calls = cfg.search_agent_max_tool_calls - prefix_tool_calls
        rec: Dict[str, Any] = dict(
            run_id=run_id, query_id=query["query_id"], seed=seed, prefix_sha1=sha1(prompt), system=C.SYSTEM,
            prefix_tool_calls=prefix_tool_calls, max_tool_calls_this_run=max_calls,
            search_agent_server=client.base_url, browse_agent_server=self.browse_client.base_url,
            edit=edit.describe() if edit else None, started=now_iso(),
            decoding_sent=dict(temperature=cfg.search_agent_temperature, top_p=client.generation_config.top_p,
                               top_k="not sent (server generation_config default)",
                               max_tokens_total=cfg.search_agent_max_tokens, seed=seed,
                               stop=client._get_all_stop_sequences()),
        )
        t0 = time.time()
        status, failure, tb = "ok", None, None
        res = None
        try:
            res = await asyncio.wait_for(client._generate_with_tools_vllm(
                prompt, max_calls, True, False, None, cfg.search_agent_temperature, None,
                cfg.search_agent_max_tokens, None, None, seed, None, on_step_callback=on_step),
                timeout=C.RUNS["run_timeout_s"])
        except asyncio.TimeoutError:
            status, failure = "timeout", f"run exceeded {C.RUNS['run_timeout_s']}s"
        except ToolInfraError as ex:
            status, failure, tb = "failed", f"tool_infra_error: {ex}", traceback.format_exc()
        except Exception as ex:
            status, failure, tb = "failed", f"{type(ex).__name__}: {ex}", traceback.format_exc()
            if INFRA_RE.search(failure):
                failure = "llm_infra_error: " + failure
                self._health[client.base_url] = (False, time.time())

        ctx.flush_pending()
        gen_text = "".join(s["text"] for s in ctx.segments)
        rec["segments"] = ctx.segments
        rec["steps"] = ctx.steps
        rec["generated_text_this_run"] = res.generated_text if res is not None else gen_text
        if res is not None:
            rec["segments_reconstruct_ok"] = (gen_text == res.generated_text)
            rec["stopped_reason"] = res.stopped_reason
            rec["total_tokens_context"] = res.total_tokens
            rec["tool_call_count_this_run"] = res.tool_call_count

        final, used_fallback = "", False
        full_assistant = assistant_prefix + rec["generated_text_this_run"]
        if status == "ok":
            try:
                if "<answer>" in full_assistant:
                    final = self.wf.search_agent.postprocess_output(SimpleNamespace(generated_text=full_assistant))
                else:
                    used_fallback = True
                    answer_agent = copy.copy(self.wf.answer_agent)
                    answer_agent.client = copy.copy(self.wf.answer_agent.client)
                    answer_agent.client.base_url = client.base_url
                    ans = await asyncio.wait_for(answer_agent(
                        question=q, history=full_assistant, dataset_name=C.AGENT["dataset_name"],
                        additional_instructions="Now please generate an based on the search results by far:",
                        generation_prefix="<answer>", max_tokens=cfg.search_agent_max_tokens,
                        temperature=cfg.search_agent_temperature, seed=seed, verbose=False),
                        timeout=C.RUNS["run_timeout_s"])
                    rec["fallback_generated_text"] = ans.generated_text
                    final = answer_agent.postprocess_output(ans)
            except asyncio.TimeoutError:
                status, failure = "timeout", "answer fallback timed out"
            except Exception as ex:
                status, failure, tb = "failed", f"answer_fallback: {type(ex).__name__}: {ex}", traceback.format_exc()

        if status == "ok":
            if res.stopped_reason == "max_tokens":
                status, failure = "failed", "context_overflow"
            elif not final.strip():
                status, failure = "no_answer", "empty final answer"

        rec.update(
            final_answer_text=final, used_answer_fallback=used_fallback,
            answer_word_count=len(final.split()),
            n_tool_calls_total=prefix_tool_calls + len(ctx.steps), n_tool_calls_after_prefix=len(ctx.steps),
            n_exceed_messages=sum(1 for s in ctx.segments if s["type"] == "exceed"),
            n_gen_calls=ctx.gen_calls,
            tokens_out=sum(self.count_tokens(s["text"]) for s in ctx.segments if s["type"] == "gen"),
            tokens_prompt_initial=self.count_tokens(prompt),
            wall_seconds=time.time() - t0, finished=now_iso(),
            cache_hits=sum(1 for s in ctx.steps if s.get("cache_hit")),
            cache_misses=sum(1 for s in ctx.steps if s.get("cache_hit") is False),
            status=status, failure_reason=failure, traceback=tb,
            valid=(status == "ok"),
        )
        if edit is not None:
            rec["blocking_log"] = edit.log
        self.release_replica(url)
        return rec
