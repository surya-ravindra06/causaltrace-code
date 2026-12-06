"""Integration test on one real query with K=1 per arm, into a throwaway data dir (CT_DATA must be set).

Checks: segments reproduce the agent context exactly; prefixes/edits assertions pass (inside build_prefixes);
delete runs never see the deleted source after step t; sham prefix == keep prefix; cache hits on replays.
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert "data_test" in os.environ.get("CT_DATA", ""), "set CT_DATA to a test dir"

from causaltrace import config as C  # noqa: E402

C.RUNS.update(k_keep=1, k_delete=1, k_sham=1)
C.SITES.update(max_sites_per_query=2)

from causaltrace.agent import Harness  # noqa: E402
from causaltrace.data import build_queries  # noqa: E402
from causaltrace.edits import matches  # noqa: E402
from causaltrace.generate import QueryState, process_query  # noqa: E402
from causaltrace.io_utils import read_json, read_jsonl  # noqa: E402


async def main():
    qs = build_queries()
    q = next(x for x in qs if x["query_id"] == sys.argv[1]) if len(sys.argv) > 1 else qs[0]
    h = Harness()
    log = C.DATA / "logs/integration.jsonl"
    summ = await process_query(h, q, asyncio.Semaphore(8), log, with_sham=True)
    print("SUMMARY", summ)
    st = QueryState(q["query_id"])
    base = st.final_record("base")
    print("base status", base["status"], base["failure_reason"], "steps", base["n_tool_calls_total"],
          "reconstruct_ok", base.get("segments_reconstruct_ok"), "words", base["answer_word_count"],
          "fallback", base["used_answer_fallback"])
    assert base.get("segments_reconstruct_ok"), "segments do not reproduce generated_text"
    sites = read_jsonl(st.dir / "sites.jsonl")
    print("sites", [(s["site_id"], s["source_type"], s["selection_reason"], s["cited_in_base"]) for s in sites])
    for rid, e in st.index.items():
        r = read_json(st.dir / e["file"])
        print(f"  {rid:28s} {e['arm']:6s} {r['status']:9s} steps_after={r['n_tool_calls_after_prefix']} "
              f"hits={r['cache_hits']} miss={r['cache_misses']} words={r['answer_word_count']} "
              f"reconstruct={r.get('segments_reconstruct_ok')} wall={r['wall_seconds']:.0f}s "
              f"{(r['failure_reason'] or '')[:80]}")
        if e["arm"] == "delete":
            site = next(s for s in sites if s["site_id"] == e["site_id"])
            for stp in r["steps"]:
                for s in stp.get("sources") or []:
                    assert not matches(s, site), f"BLOCKING FAILED in {rid} step {stp['step']}"
            prefix = (st.dir / r["prefix_file"]).read_text()
            if len(site["text"].strip()) > 40:
                assert site["text"].strip()[:300] not in prefix, "deleted text still present in edited prefix"
            print("     blocking log:", r.get("blocking_log"))
    print("cache stats", h.cache.stats)
    print("INTEGRATION OK")


asyncio.run(main())
