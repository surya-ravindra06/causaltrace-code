"""Step-level DPO data, part 1 (phase 2): decision states + candidate next actions. dr_agent env.

  --make-states : pick decision states from ok base runs (train-split deletion queries + phase2 DPO-state queries).
                  A state = the exact prompt string right before DR Tulu generated the call of a search step
                  (base prompt + trajectory segments before that generation). At most --per-query states per query,
                  prompt <= --max-prompt-tokens. Writes DATA/phase2/dpo/states.jsonl (deterministic).
  --sample      : for each state, N candidate next actions sampled with DR Tulu's OWN single-step generator
                  (client._generate_single_response_vllm, same stop sequences / temperature / dynamic max tokens as
                  the agent loop), the tool call found with client._find_first_tool_call and executed through the
                  same cached, rate-limited tool wrapper as every other run. Candidates are appended to
                  DATA/phase2/dpo/candidates/<state_id>.json (resumable; one file per state, written atomically).
                  Needs vLLM DR Tulu + Qwen3-8B + MCP (run inside slurm/dpo_sample.sbatch).
"""
import argparse
import asyncio
import copy
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.io_utils import atomic_write_json, read_jsonl, sha256  # noqa: E402

OUT = C.DATA / "phase2" / "dpo"
SEARCH_TOOLS = {"snippet_search": "s2", "google_search": "serper"}


def base_runs():
    """(runs_dir, query dict) for every query whose base run is ok: deletion train split + phase2 DPO states."""
    from causaltrace.data import load_queries
    out = [(C.DATA / "runs", q) for q in load_queries() if q["split"] == "train"]
    out += [(C.DATA / "phase2" / "dpo_states" / "runs", q)
            for q in read_jsonl(C.DATA / "phase2" / "queries_dpo_states.jsonl")]
    return out


def make_states(args):
    """Deterministic per query (rng seeded by query id), so states stay stable when more queries are added.
    Train-split deletion queries' states are always kept; DPO-state queries fill up to --max-states."""
    from causaltrace.agent import Harness
    h = Harness()
    states, n_q = [], 0
    for rd, q in base_runs():
        if args.sources != "all" and (rd.name == "runs" and rd.parent.name == "dpo_states") != (args.sources == "dpo"):
            continue
        idx_p = rd / q["query_id"] / "index.json"
        if not idx_p.exists():
            continue
        idx = json.loads(idx_p.read_text())
        if idx.get("base", {}).get("status") != "ok":
            continue
        rec = json.loads((rd / q["query_id"] / idx["base"]["file"]).read_text())
        segs, steps = rec["segments"], {s["step"]: s for s in rec["steps"]}
        bp = h.base_prompt(q["question"])
        cands = []
        for k, sg in enumerate(segs):
            if sg["type"] != "tool" or k == 0 or segs[k - 1]["type"] != "gen":
                continue
            st = steps.get(sg.get("step"))
            if st is None or st["tool_name"] not in SEARCH_TOOLS:
                continue
            prefix = bp + "".join(x["text"] for x in segs[: k - 1])
            seen_ids, seen_hashes = set(), set()
            for s2 in rec["steps"]:
                if s2["step"] < st["step"]:
                    for src in s2.get("sources") or []:
                        seen_ids.add(src["source_id"]); seen_hashes.add(src["text_hash"])
            cands.append(dict(prefix=prefix, step=st["step"], orig_action=segs[k - 1]["text"],
                              orig_tool=st["tool_name"], n_prior_tool_calls=st["step"] - 1,
                              seen_source_ids=sorted(seen_ids), seen_text_hashes=sorted(seen_hashes)))
        cands = [c for c in cands if h.count_tokens(c["prefix"]) <= args.max_prompt_tokens]
        random.Random(f"states|{q['query_id']}").shuffle(cands)
        n_q += 1
        for c in cands[: args.per_query]:
            c.update(state_id=f"{q['query_id']}__t{c['step']}", query_id=q["query_id"], question=q["question"],
                     domain=q["domain"], source_runs_dir=str(rd.relative_to(C.DATA)))
            states.append(c)
    tr = [x for x in states if x["source_runs_dir"] == "runs"]
    dp = [x for x in states if x["source_runs_dir"] != "runs"]
    random.Random(20261204).shuffle(dp)
    states = tr + dp[: max(0, args.max_states - len(tr))] if args.max_states else tr + dp
    random.Random(7).shuffle(states)  # sampling order only
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "states.jsonl", "w") as f:
        for s in states:
            f.write(json.dumps(s) + "\n")
    print(f"{len(states)} states from {n_q} queries -> {OUT / 'states.jsonl'}")


async def sample(args):
    from causaltrace.agent import Harness, RunCtx, TracedTool
    from causaltrace.io_utils import now_iso, to_jsonable
    h = Harness()
    states = read_jsonl(OUT / "states.jsonl")
    r = (args.rotate * len(states)) // max(args.num_shards, 1)
    states = states[r:] + states[:r]
    cdir = OUT / "candidates"
    cdir.mkdir(parents=True, exist_ok=True)
    cfg = h.cfg
    sem = asyncio.Semaphore(args.concurrency)
    stats = {"done": 0, "skipped": 0, "errors": 0}

    async def one_candidate(s, j, url):
        seed = int(sha256(f"dpo|{s['state_id']}|{j}")[:8], 16) & 0x7FFFFFFF
        q = {"query_id": s["query_id"], "question": s["question"]}
        ctx = RunCtx(h, q, f"{s['state_id']}__cand{j}", None, s["n_prior_tool_calls"])
        client = copy.copy(h.client)  # same as Harness.run
        client.base_url = url
        tools = [TracedTool(h.wf.search_tool, "s2", ctx), TracedTool(h.wf.search_tool2, "serper", ctx),
                 TracedTool(h.wf.composed_browse_tool, "browse", ctx)]
        client.tools = tools
        rec = dict(cand=j, seed=seed, server=url, t=now_iso())
        try:
            dyn = client._calculate_dynamic_max_tokens(s["prefix"], cfg.search_agent_max_tokens)
            resp = await client._generate_single_response_vllm(
                s["prefix"], stop_sequences=client._get_all_stop_sequences(), temperature=cfg.search_agent_temperature,
                top_p=None, max_tokens=dyn, top_k=None, repetition_penalty=None, seed=seed)
            rec["response"] = resp
            tool = client._find_first_tool_call(resp)
            if tool is None:
                rec["kind"] = "no_tool_call"
                return rec
            rec["tool_name"] = tool.name
            if tool.name not in SEARCH_TOOLS:
                rec["kind"] = "non_search_tool"
                return rec
            out = await tool(resp)
            text = tool.format_result(out) if getattr(out, "called", True) else None
            st = ctx.steps[-1] if ctx.steps else (ctx.pending or {})
            seen_i, seen_h = set(s["seen_source_ids"]), set(s["seen_text_hashes"])
            srcs = st.get("sources") or []
            for x in srcs:
                x["new_to_prefix"] = x["source_id"] not in seen_i and x["text_hash"] not in seen_h
            rec.update(kind="search", tool_args=st.get("tool_args"), tool_output_text=text, sources=srcs,
                       cache_hit=st.get("cache_hit"), n_sources=len(srcs),
                       n_new_sources=sum(x["new_to_prefix"] for x in srcs))
        except Exception as ex:  # infra errors: recorded, candidate excluded (never shown to anyone)
            rec.update(kind="error", error=f"{type(ex).__name__}: {str(ex)[:500]}")
        return rec

    async def one_state(s):
        p = cdir / f"{s['state_id']}.json"
        if p.exists():
            stats["skipped"] += 1
            return
        async with sem:
            if p.exists():  # re-check after waiting: another job (or rotation) may have written it meanwhile
                stats["skipped"] += 1
                return
            url = await h.acquire_replica(s["state_id"])
            try:
                cands = await asyncio.gather(*[one_candidate(s, j, url) for j in range(args.n)])
            finally:
                h.release_replica(url)
        if p.exists():
            return
        if sum(c["kind"] == "error" for c in cands) > args.n // 2:
            stats["errors"] += 1  # leave the file absent -> retried on the next pass
            return
        atomic_write_json(p, {"state_id": s["state_id"], "n": args.n, "candidates": cands,
                              "system": C.SYSTEM, "created": now_iso()})
        stats["done"] += 1
        if stats["done"] % 20 == 0:
            print(json.dumps({**stats, "t": now_iso(), "cache": h.cache.stats}), flush=True)

    await asyncio.gather(*[one_state(s) for s in states])
    print("DONE", json.dumps({**stats, "cache": h.cache.stats}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-states", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--per-query", type=int, default=3)
    ap.add_argument("--max-prompt-tokens", type=int, default=12000)
    ap.add_argument("--max-states", type=int, default=2500)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--sources", default="all", help="train | dpo | all")
    ap.add_argument("--concurrency", type=int, default=8, help="states in flight per job")
    ap.add_argument("--rotate", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if a.make_states:
        make_states(a)
    if a.sample:
        asyncio.run(sample(a))
    sys.stdout.flush()
    import os
    os._exit(0)
