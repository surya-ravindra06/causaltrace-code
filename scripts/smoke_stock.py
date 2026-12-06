"""Smoke test: run the STOCK DR Tulu workflow (unmodified) on one ResearchQA question.

Purpose: confirm vLLM x2 + MCP + Serper/S2/Jina all work end to end, and dump the
raw trace so the harness parsers can be checked against real output.
Writes: $P/smoke/stock_<qid>.json  (never overwrites; adds a timestamp)
"""
import asyncio, json, os, sys, time
from pathlib import Path

import pandas as pd

AGENT_DIR = Path(os.environ["DR_TULU_AGENT_DIR"])
sys.path.insert(0, str(AGENT_DIR))
from workflows.auto_search_sft import AutoReasonSearchWorkflow  # noqa: E402


def to_jsonable(x):
    if hasattr(x, "model_dump"):
        return to_jsonable(x.model_dump())
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x if isinstance(x, (str, int, float, bool, type(None))) else repr(x)


async def main():
    P = Path(os.environ["P"])
    df = pd.read_parquet(P / "data/researchqa_raw/full.parquet")
    row = df[df["id"] == sys.argv[1]].iloc[0] if len(sys.argv) > 1 else df.iloc[0]
    wf = AutoReasonSearchWorkflow(
        configuration=str(AGENT_DIR / "workflows/auto_search_sft.yaml"),
        skip_service_check=True,
        search_tool_name="s2",
        use_browse_agent=True,
        browse_tool_name="jina",
        search_agent_max_tool_calls=10,
    )
    t0 = time.time()
    res = await wf(problem=row["query"], dataset_name="researchqa", verbose=False)
    dt = time.time() - t0
    out = P / "smoke"
    out.mkdir(exist_ok=True)
    f = out / f"stock_{row['id']}_{int(time.time())}.json"
    rec = {"query_id": row["id"], "question": row["query"], "wall_seconds": dt,
           "final_response": res["final_response"],
           "full_traces": to_jsonable(res["full_traces"]),
           "searched_links": res.get("searched_links"), "browsed_links": res.get("browsed_links")}
    f.write_text(json.dumps(rec, indent=1))
    tr = res["full_traces"]
    print(f"wrote {f}\nwall {dt:.0f}s  tool_calls {getattr(tr, 'tool_call_count', '?')}  "
          f"stopped {getattr(tr, 'stopped_reason', '?')}  answer_words {len(res['final_response'].split())}")
    for tc in getattr(tr, "tool_calls", []):
        print(" -", tc.tool_name, "| err:", (tc.error or "")[:80], "| out chars:", len(tc.output or ""))


if __name__ == "__main__":
    asyncio.run(main())
