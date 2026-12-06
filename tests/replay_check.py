"""Spec 8.1 replay check: greedy (temperature 0) base run, then greedy resume of the UNEDITED prefix at step t.
The resumed tool-call sequence must equal the base run's sequence after t. Writes to CT_DATA (test dir) only.
  CT_DATA=$P/data_test python tests/replay_check.py <query_id> [t]
"""
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert "data_test" in os.environ.get("CT_DATA", ""), "set CT_DATA to a test dir"
from causaltrace import config as C  # noqa: E402
from causaltrace.agent import Harness  # noqa: E402
from causaltrace.data import build_queries  # noqa: E402
from causaltrace.io_utils import atomic_write_json, now_iso  # noqa: E402


def calls(rec):
    return [(s["tool_name"], (s.get("tool_args") or {}).get("content")) for s in rec["steps"]]


async def main():
    qs = build_queries()
    q = next(x for x in qs if x["query_id"] == sys.argv[1]) if len(sys.argv) > 1 else qs[0]
    t = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    h = Harness()
    h.cfg.search_agent_temperature = 0.0  # greedy for this check only
    base = await h.run(q, run_id=f"{q['query_id']}__replay_base", seed=1)
    assert base["status"] == "ok", base["failure_reason"]
    t = min(t, len(base["steps"]) - 1)
    bp = h.base_prompt(q["question"])
    segs = base["segments"]
    idx = next(i for i, s in enumerate(segs) if s["type"] == "tool" and s.get("step") == t)
    prefix = bp + "".join(s["text"] for s in segs[: idx + 1])
    res = await h.run(q, run_id=f"{q['query_id']}__replay_t{t}", seed=1, prefix=prefix, prefix_tool_calls=t)
    a, b = calls(base)[t:], calls(res)
    same_calls = a == b
    same_text = base["generated_text_this_run"][len(prefix) - len(bp):] == res["generated_text_this_run"]
    out = {"query_id": q["query_id"], "t": t, "base_calls_after_t": a, "resumed_calls": b,
           "tool_calls_match": same_calls, "generated_text_identical": same_text,
           "cache_hits_resumed": res["cache_hits"], "cache_misses_resumed": res["cache_misses"], "created": now_iso(),
           "note": "vLLM is not batch-invariant; text may differ in rare tokens even when greedy"}
    atomic_write_json(C.DATA / "replay" / f"{q['query_id']}__t{t}.json", {**out, "base": base, "resumed": res})
    print(json.dumps(out, indent=1))


asyncio.run(main())
