"""Rubric judging for phase 2 evaluation runs (test_mini), with a hard spending cap. Judge env.

Same scorer as phase 1 (llm_stage.score_rubric: official ResearchQA batching/retry semantics, same prompt, same
gemini-3.8-flash settings). Rubric only (no claims). Score files go to DATA/phase2/eval/<system>/scores/rubric/
(phase 1 paths are keyed by run_id, which is "<qid>__base" for every system, so they must be namespaced).

Budget: DATA/phase2/judge_ledger.json keeps measured spend per provider (from each response's usage metadata:
input $0.75/M, output+thinking $3.75/M, x0.5 for batch). Before a pass, at most
floor(remaining / (est_cost_per_run * 1.25)) runs are submitted; the pass stops scheduling once the cap is hit.

  CT_JUDGE_PROVIDER=gemini-batch CT_BATCH_STORE=phase2 python scripts/judge_eval.py --systems dr_tulu_released \
      --cap-usd 13
  CT_JUDGE_PROVIDER=vertex python scripts/judge_eval.py --systems dpo_random --cap-usd 23
"""
import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.io_utils import atomic_write_json, now_iso, read_json, read_jsonl  # noqa: E402
from causaltrace.scoring import llm_stage  # noqa: E402

LEDGER = C.DATA / "phase2" / "judge_ledger.json"
PRICE_IN, PRICE_OUT = 0.75, 3.75  # $/M tokens, gemini-3.8-flash (introductory, through 2026-12-31)
EST_PER_RUN = {"gemini-batch": 0.0050, "vertex": 0.0100}  # measured on phase 1 rubric files


def cost_of(rec, provider):
    c = 0.0
    for cl in rec.get("calls") or []:
        u = cl.get("usage") or {}
        c += ((u.get("prompt_tokens") or 0) * PRICE_IN + ((u.get("completion_tokens") or 0) +
                                                          (u.get("thoughts_tokens") or 0)) * PRICE_OUT) / 1e6
    return c * (0.5 if provider == "gemini-batch" else 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="", help="comma-separated system names under phase2/eval/")
    ap.add_argument("--oracle", action="store_true", help="judge the oracle rollouts (phase2/oracle, items.jsonl)")
    ap.add_argument("--oracle-clean-only", action="store_true",
                    help="with --oracle: only runs with no tool error after the prefix (oracle/tool_errors.json)")
    ap.add_argument("--cap-usd", type=float, required=True, help="cap for THIS provider (cumulative, ledger)")
    ap.add_argument("--concurrency", type=int, default=100000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    provider = C.JUDGE["provider"]
    assert provider in EST_PER_RUN, provider
    assert a.systems or a.oracle
    qs = {q["query_id"]: q for q in read_jsonl(C.DATA / "phase2" / "queries_test_mini.jsonl")}
    if a.oracle:
        qs.update({q["query_id"]: q for q in read_jsonl(C.DATA / "phase2" / "queries_dpo_states.jsonl")})
    ledger = read_json(LEDGER, {}) or {}
    spent = ledger.get(provider, {}).get("usd", 0.0)
    todo = []
    if a.oracle:  # every ok oracle continuation, in items.jsonl order (states shuffled at selection)
        od = C.DATA / "phase2" / "oracle"
        idx_cache, terr = {}, read_json(od / "tool_errors.json", None)
        dirty = []  # clean runs (no tool error after the prefix) are judged first; Serper credits ran out 2026-12-05
        for it in read_jsonl(od / "items.jsonl"):
            qid = it["query_id"]
            if qid not in idx_cache:
                idx_cache[qid] = read_json(od / "runs" / qid / "index.json", None) or {}
            for r in range(it["rollouts"]):
                e = idx_cache[qid].get(f"or__{it['state_id'].split('__')[-1]}__c{it['cand']}__r{r}")
                if not e or e["status"] != "ok":
                    continue
                rec = read_json(od / "runs" / qid / e["file"])
                out = od / "scores" / "rubric" / f"{rec['run_id']}__{C.VERSION_TAGS['rubric']}.json"
                if not out.exists():
                    bad = terr is not None and (terr.get(f"{qid}/{rec['run_id']}") or {"n_err": 1})["n_err"] > 0
                    (dirty if bad else todo).append(("oracle", rec, out))
        if not a.oracle_clean_only:
            todo += dirty
    for system in [x for x in a.systems.split(",") if x]:
        ed = C.DATA / "phase2" / "eval" / system
        for qid in sorted(qs):
            idx = read_json(ed / "runs" / qid / "index.json", None)
            if not idx or idx.get("base", {}).get("status") != "ok":
                continue
            rec = read_json(ed / "runs" / qid / idx["base"]["file"])
            out = ed / "scores" / "rubric" / f"{rec['run_id']}__{C.VERSION_TAGS['rubric']}.json"
            if not out.exists():
                todo.append((system, rec, out))
    remaining = a.cap_usd - spent
    n_allowed = max(0, math.floor(remaining / (EST_PER_RUN[provider] * 1.25)))
    if a.limit:
        n_allowed = min(n_allowed, a.limit)
    sel = todo[:n_allowed]
    print(f"[judge_eval {now_iso()[:19]}] provider={provider} spent=${spent:.2f} cap=${a.cap_usd:.2f} "
          f"todo={len(todo)} submitting={len(sel)}", flush=True)
    if not sel:
        return
    sem = asyncio.Semaphore(a.concurrency)
    stats, new_cost = {}, [0.0]

    async def one(system, rec, out):
        async with sem:
            orig = llm_stage.rubric_path
            out.parent.mkdir(parents=True, exist_ok=True)
            llm_stage.rubric_path = lambda run_id, _o=out: _o  # namespaced output (same scorer)
            try:
                r = await llm_stage.score_rubric(rec["run_id"], qs[rec["query_id"]], rec["final_answer_text"])
            finally:
                llm_stage.rubric_path = orig
            stats[r["status"]] = stats.get(r["status"], 0) + 1
            new_cost[0] += cost_of(r, provider)

    async def run_all():
        await asyncio.gather(*[one(*x) for x in sel])

    asyncio.run(run_all())
    ledger.setdefault(provider, {"usd": 0.0, "n_runs": 0})
    ledger[provider]["usd"] = round(ledger[provider]["usd"] + new_cost[0], 4)
    ledger[provider]["n_runs"] += len(sel)
    ledger[provider]["updated"] = now_iso()
    ledger.setdefault("history", []).append(dict(t=now_iso(), provider=provider, systems=a.systems or "oracle", n=len(sel),
                                                 usd=round(new_cost[0], 4), stats=stats))
    atomic_write_json(LEDGER, ledger)
    print(f"[judge_eval] done: {stats}; this pass ${new_cost[0]:.2f}; {provider} total ${ledger[provider]['usd']:.2f}",
          flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
