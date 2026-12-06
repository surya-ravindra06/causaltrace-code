"""Oracle check (phase 2 redesign, 2026-12-05): is the explainer's predicted action value related to what actually
happens when the agent takes that action? Independent of whether DPO generalizes.

Design (decided before any oracle rollout was run):
  States : DPO decision states from the phase 2 DPO-state questions only (new ResearchQA questions; the explainer
           never saw any site from them). Train-split deletion queries are excluded.
  Group  : per state, the candidates of ONE count-matched group (same tool, same number of eligible sources >= 1,
           distinct result sets), the largest group (ties broken at random); states need a group of >= 3.
  Cands  : up to 4 candidates sampled at random from that group (not by any reward, so every scorer is
           compared on the same, unselected data).
  Rollout: for each candidate, R=2 continuations of DR Tulu from  state prefix + candidate action + its tool output
           (exactly the strings the agent loop would have appended), same harness / decoding / tool cache as every
           other run, prefix_tool_calls = prior calls + 1. Seeds deterministic (generate.seed_for).
  Outcome: rubric coverage of the final answer (judge_eval.py --oracle, same judge), whether the final answer
           cites the candidate's sources (free), answer length / tool calls.
  Analysis (oracle_analysis.py): within-state association between each scorer (V_pred_T2, V_similarity, V_pred_T1,
           random) and the realized outcome; state-clustered bootstrap.

  --select : writes DATA/phase2/oracle/items.jsonl (deterministic) and prints the plan.
  --run    : inside slurm/eval_gen.sbatch (CT_P2_CMD, CT_RUNS_DIR=phase2/oracle/runs). Resumable; per-query locks so
             several jobs can share the list (--rotate k --num-shards n).
"""
import argparse
import asyncio
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.io_utils import atomic_write_json, now_iso, read_jsonl, slurm_info  # noqa: E402

DPO = C.DATA / "phase2" / "dpo"
OUT = C.DATA / "phase2" / "oracle"


def select(a):
    states = [s for s in read_jsonl(DPO / "states.jsonl") if s["source_runs_dir"] != "runs"]
    rng = random.Random(20261205)
    elig = []
    for s in states:
        sp, cp = DPO / "scores" / f"{s['state_id']}.json", DPO / "candidates" / f"{s['state_id']}.json"
        if not sp.exists() or not cp.exists():
            continue
        recs = json.loads(sp.read_text())["recs"]
        cands = {c["cand"]: c for c in json.loads(cp.read_text())["candidates"]}
        groups = defaultdict(list)
        seen_resp = set()
        for r in recs:
            if r["kind"] != "search" or r.get("n_eligible", 0) < 1:
                continue
            c = cands[r["cand"]]
            key = frozenset(x["text_hash"] for x in c.get("sources") or [])  # distinct RESULTS, not just wording
            if not c.get("tool_output_text") or key in seen_resp:
                continue
            seen_resp.add(key)
            groups[(r["tool_name"], r["n_eligible"])].append(r)
        if not groups:
            continue
        mx = max(len(g) for g in groups.values())
        if mx < 3:
            continue
        keys = sorted(k for k, g in groups.items() if len(g) == mx)
        g = groups[keys[random.Random(s["state_id"]).randrange(len(keys))]]
        pick = random.Random("oracle|" + s["state_id"]).sample(g, min(a.cands, len(g)))
        elig.append((s, pick))
    rng.shuffle(elig)
    sel = elig[: a.states]
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT / "items.jsonl", "w") as f:
        for s, pick in sel:
            for r in pick:
                f.write(json.dumps(dict(
                    state_id=s["state_id"], query_id=s["query_id"], domain=s["domain"], cand=r["cand"],
                    tool_name=r["tool_name"], n_eligible=r["n_eligible"], V_pred_T2=r["V_pred_T2"],
                    V_pred_T1=r["V_pred_T1"], V_similarity=r["V_similarity"],
                    snippet_ids=[d["snippet_id"] for d in r["sources"]],
                    eligible_snippet_ids=[d["snippet_id"] for d in r["sources"] if d["eligible"]],
                    n_prior_tool_calls=s["n_prior_tool_calls"], rollouts=a.rollouts)) + "\n")
                n += 1
    meta = dict(created=now_iso(), n_states_eligible=len(elig), n_states=len(sel), n_items=n, rollouts=a.rollouts,
                n_runs=n * a.rollouts, cands_per_state=a.cands, seed=20261205)
    atomic_write_json(OUT / "items_meta.json", meta)
    print(json.dumps(meta))


async def run(a):
    from causaltrace.agent import Harness
    from causaltrace.generate import QueryState, ensure_run, save_prefix
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_generation import claim, finish
    assert C.RUNS_DIR == "phase2/oracle/runs", C.RUNS_DIR
    items = read_jsonl(OUT / "items.jsonl")
    states = {s["state_id"]: s for s in read_jsonl(DPO / "states.jsonl")}
    qs = {q["query_id"]: q for q in read_jsonl(C.DATA / "phase2" / "queries_dpo_states.jsonl")}
    by_q = defaultdict(list)  # lock + process per QUERY: all runs of a query share runs/<qid>/index.json
    for it in items:
        by_q[it["query_id"]].append(it)
    order = list(by_q)
    r0 = (a.rotate * len(order)) // max(a.num_shards, 1)
    order = order[r0:] + order[:r0]
    h = Harness()
    job = slurm_info().get("SLURM_JOB_ID") or "nojob"
    log = C.DATA / "logs" / f"oracle_{job}_{int(time.time())}.jsonl"
    sem = asyncio.Semaphore(C.CONCURRENCY["runs_per_job"])
    qsem = asyncio.Semaphore(C.CONCURRENCY["queries_in_flight"])
    stats = defaultdict(int)

    async def one_query(qid):
        async with qsem:
            if job != "nojob" and not claim(qid, job):
                stats["skipped"] += 1
                return
            q = qs[qid]
            st = QueryState(qid)
            tasks = []
            cache = {}
            for it in by_q[qid]:
                sid = it["state_id"]
                s = states[sid]
                if sid not in cache:
                    cache[sid] = {c["cand"]: c for c in
                                  json.loads((DPO / "candidates" / f"{sid}.json").read_text())["candidates"]}
                c = cache[sid][it["cand"]]
                prefix = s["prefix"] + c["response"] + c["tool_output_text"]
                save_prefix(st, prefix)
                for r in range(it["rollouts"]):
                    rid = f"or__{sid.split('__')[-1]}__c{it['cand']}__r{r}"
                    meta = dict(arm="oracle", state_id=sid, cand=it["cand"], rollout=r, edit_step=None)
                    tasks.append(ensure_run(h, st, q, rid, meta, prefix, s["n_prior_tool_calls"] + 1, None, sem, log))
            recs = await asyncio.gather(*tasks, return_exceptions=True)
            err = [x for x in recs if isinstance(x, Exception)]
            for x in recs:
                stats["exception" if isinstance(x, Exception) else (x or {}).get("status", "none")] += 1
            if err:
                print(json.dumps({"query_id": qid, "exception": repr(err[0])[:300]}), flush=True)
            if job != "nojob":
                finish(qid, job, {"error": str(err[0])} if err else {})
            stats["queries"] += 1
            print(json.dumps({"query_id": qid, **stats, "t": now_iso()[:19], "cache": h.cache.stats}), flush=True)

    await asyncio.gather(*[one_query(qid) for qid in order])
    print("DONE", json.dumps({**stats, "cache": h.cache.stats}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--states", type=int, default=200)
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--rollouts", type=int, default=2)
    ap.add_argument("--rotate", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if a.select:
        select(a)
    if a.run:
        asyncio.run(run(a))
    sys.stdout.flush()
    import os
    os._exit(0)
