"""One real rubric batch + one claims extraction through causaltrace.scoring.judge (no score files written).
Saves the raw calls to DATA/reports/judge_smoke__<ts>.json."""
import asyncio, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C
from causaltrace.data import load_queries
from causaltrace.io_utils import now_iso, read_json, write_new_json
from causaltrace.scoring import judge
from causaltrace.scoring.llm_stage import parse_claims
from causaltrace.scoring.prompts import RUBRIC_LABELS, claims_prompt, rubric_prompt, strip_cite_tags

async def main():
    q = next(q for q in load_queries() if q["pilot"] and (C.DATA / "runs" / q["query_id"] / "index.json").exists())
    d = C.DATA / "runs" / q["query_id"]
    rec = read_json(d / read_json(d / "index.json")["base"]["file"])
    ans = rec["final_answer_text"]
    batch = [r["rubric_item"] for r in q["rubric"]][: C.JUDGE["rubric_batch_size"]]
    r1 = await judge.call(rubric_prompt(ans, batch))
    lines = [l.strip() for l in r1["text"].splitlines() if l.strip()]
    r2 = await judge.call(claims_prompt(strip_cite_tags(ans)), json_mode=True)
    claims = parse_claims(r2["text"])
    out = {"judge": C.JUDGE, "query_id": q["query_id"], "run_id": rec["run_id"], "rubric_batch": batch,
           "rubric_lines": lines, "rubric_lines_valid": [l in RUBRIC_LABELS for l in lines],
           "n_claims": len(claims), "rubric_call": r1, "claims_call": r2, "created": now_iso()}
    p = C.DATA / "reports" / f"judge_smoke__{now_iso()[:19].replace(':', '')}.json"
    write_new_json(p, out)
    print("model_version:", r1["response"].get("model_version"))
    print("rubric:", len(batch), "items ->", len(lines), "lines; valid:", all(out["rubric_lines_valid"]), lines)
    print("claims:", len(claims), "| first:", claims[0][:120] if claims else None)
    print("usage rubric:", {k: v for k, v in r1["usage"].items() if k != "raw"})
    print("usage claims:", {k: v for k, v in r2["usage"].items() if k != "raw"})
    print("latency:", round(r1["latency_s"], 1), round(r2["latency_s"], 1), "| saved", p)

asyncio.run(main())
