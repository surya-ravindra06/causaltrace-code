"""Scoring entry point (separate, resumable job).

  python scripts/run_scoring.py --stage judge   [--pilot]   # Gemini: rubric coverage + claims, per final ok run
  python scripts/run_scoring.py --stage labels  [--pilot]   # GPU: NLI/embeddings -> pairs -> labels parquet
Outputs are versioned and never overwritten: labels/sites__<tags>__<timestamp>.parquet (+ LATEST.json pointer).
"""
import argparse
import os
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.data import load_queries  # noqa: E402
from causaltrace.generate import QueryState  # noqa: E402
from causaltrace.io_utils import atomic_write_json, now_iso  # noqa: E402
from causaltrace.manifest import write_manifest  # noqa: E402


def select(args):
    qs = load_queries()
    if args.pilot:
        qs = [q for q in qs if q["pilot"]]
    if args.query_ids:
        qs = [q for q in qs if q["query_id"] in args.query_ids.split(",")]
    return qs


def final_ok_runs(qs):
    out = []
    for q in qs:
        d = C.DATA / "runs" / q["query_id"]
        if not (d / "index.json").exists():
            continue
        st = QueryState(q["query_id"])
        for rid, e in st.index.items():
            if e["status"] == "ok":
                out.append(st.final_record(rid))
    return out


def _gen_jobs_alive() -> bool:
    """True while any full-run generation job (ct_full_sNN) is running or pending (squeue on the compute node)."""
    import subprocess
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%j"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception as ex:
        print(f"squeue failed ({ex}); assuming generation still alive", flush=True)
        return True
    return any(l.strip().startswith("ct_full_s") for l in out.splitlines())


async def stage_judge(args):
    """One pass (default), or --loop: repeat passes while generation is alive, then until a pass adds nothing."""
    import random
    from causaltrace.scoring.llm_stage import claims_path, judge_runs, rubric_path
    qs = select(args)
    qd = {q["query_id"]: q for q in qs}
    n_pass = 0
    while True:
        n_pass += 1
        runs = final_ok_runs(qs)
        if args.sample:
            runs = random.Random(args.seed).sample(sorted(runs, key=lambda r: r["run_id"]), min(args.sample, len(runs)))
            atomic_write_json(C.DATA / "reports" / f"judge_sample__{'pilot' if args.pilot else 'all'}__n{args.sample}"
                              f"_seed{args.seed}.json", sorted(r["run_id"] for r in runs))
        todo = [r for r in runs if not (rubric_path(r["run_id"]).exists() and claims_path(r["run_id"]).exists())]
        print(f"[pass {n_pass} {now_iso()[:19]}] {len(runs)} final ok runs, {len(todo)} need judging", flush=True)
        made = 0
        if todo:
            stats = await judge_runs(todo, qd, concurrency=args.concurrency)
            made = sum(1 for r in todo if rubric_path(r["run_id"]).exists() and claims_path(r["run_id"]).exists())
            print(f"[pass {n_pass}] judge stats {json.dumps(stats)}; fully scored now {made}/{len(todo)}", flush=True)
        if not args.loop:
            break
        if not _gen_jobs_alive() and made == 0:
            print(f"[pass {n_pass}] generation finished and nothing left to score -> exit", flush=True)
            break
        await asyncio.sleep(args.loop_sleep)
    try:
        from causaltrace.scoring.gemini_batch import _BATCHER
        if _BATCHER is not None:
            print("batch stats", json.dumps(_BATCHER.stats), flush=True)
    except Exception:
        pass


def stage_labels(args):
    import pandas as pd
    from causaltrace.scoring.labels_stage import label_query
    from causaltrace.scoring.metrics_stage import ClaimMatcher, Models
    qs_all = select(args)
    qd = {x["query_id"]: x for x in qs_all}
    qs = [q for i, q in enumerate(sorted(qs_all, key=lambda q: q["query_id"])) if i % args.num_shards == args.shard]
    print(f"labels shard {args.shard}/{args.num_shards}: {len(qs)} of {len(qs_all)} queries; "
          f"label_max_k={C.RUNS['label_max_k']} tags={C.VERSION_TAGS}", flush=True)
    m = ClaimMatcher(Models())
    rows = []
    for i, q in enumerate(qs):
        t0 = time.time()
        r = label_query(q["query_id"], qd, m)
        rows += r
        print(f"[{i+1}/{len(qs)}] {q['query_id']}: {len(r)} sites in {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    tag = f"{C.VERSION_TAGS['rubric']}__{C.VERSION_TAGS['claims']}__{C.VERSION_TAGS['pairs']}"
    shard = f"__shard{args.shard:02d}of{args.num_shards:02d}" if args.num_shards > 1 else ""
    name = f"sites__{'pilot' if args.pilot else 'all'}__{tag}{shard}__{now_iso()[:19].replace(':', '')}.parquet"
    out = C.DATA / "labels" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    for col in df.columns:  # lists -> json strings for parquet portability
        if df[col].map(lambda v: isinstance(v, (list, dict, tuple))).any():
            df[col] = df[col].map(lambda v: json.dumps(v) if isinstance(v, (list, dict, tuple)) else v)
    df.to_parquet(out, index=False)
    if args.num_shards == 1:  # shard parts are combined by scripts/merge_labels.py (which writes LATEST)
        atomic_write_json(C.DATA / "labels" / f"LATEST_{'pilot' if args.pilot else 'all'}.json",
                          {"file": name, "n_rows": len(df), "created": now_iso()})
    print(f"wrote {out} ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["judge", "labels"], required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--query-ids", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--loop", action="store_true", help="judge: keep passing while ct_full_* generation jobs exist")
    ap.add_argument("--loop-sleep", type=int, default=600)
    ap.add_argument("--sample", type=int, default=0, help="judge: deterministic random sample of N runs (checks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="labels: this shard (queries sorted by id, i %% n)")
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    write_manifest(f"score_{a.stage}_{'pilot' if a.pilot else 'all'}")
    if a.stage == "judge":
        asyncio.run(stage_judge(a))
    else:
        stage_labels(a)
    sys.stdout.flush()
    os._exit(0)
