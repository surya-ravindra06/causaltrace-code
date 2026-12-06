"""Generation entry point (one process per shard; all runs of a query stay in this process).

  python scripts/run_generation.py --pilot                 # 10 pilot queries, with sham arm
  python scripts/run_generation.py --shard 3 --num-shards 20  # full run (no sham)
  python scripts/run_generation.py --query-ids A,B --sham  # specific queries
  python scripts/run_generation.py --steal-from 2,5 --num-shards 6  # helper: takes shard 2/5 queries from the back
  ... --steal-from 0,1 --steal-guard 0,1   # shards whose job ignores locks: only queries >15 positions past its frontier
Resumable: rerunning skips every run whose index entry is final.
Query locks (2026-12-02, inside Slurm only): before a query, mkdir data/locks/q/<query_id> (owner = job id); a query
held by another RUNNING job is skipped, a stale lock is taken over, a finished query gets a "done" file. This lets
helper jobs split the queries of slow-to-start shards without ever running a query twice at the same time.
"""
import argparse
import os
import subprocess
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltrace import config as C  # noqa: E402
from causaltrace.data import build_queries  # noqa: E402
from causaltrace.io_utils import now_iso, slurm_info  # noqa: E402
from causaltrace.manifest import write_manifest  # noqa: E402


QLOCKS = C.DATA / "locks" / ("q" if C.RUNS_DIR == "runs" else "q__" + C.RUNS_DIR.replace("/", "__"))


def _job_running(job):
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job), "-t", "RUNNING"], capture_output=True, text=True,
                             timeout=60)
        if out.returncode != 0 and "invalid job id" in out.stderr.lower():
            return False  # job already purged from slurmctld -> certainly not running (fix 2026-12-03)
        return bool(out.stdout.strip()) or out.returncode != 0  # unsure (squeue error) -> treat as running
    except Exception:
        return True


def claim(qid, job):
    """True if this job may process qid now. Never claims a done query or one held by another running job."""
    d = QLOCKS / qid
    QLOCKS.mkdir(parents=True, exist_ok=True)
    try:
        d.mkdir()
    except FileExistsError:
        if (d / "done").exists():
            return False
        owner = (d / "job").read_text().strip() if (d / "job").exists() else ""
        if owner and owner != job and _job_running(owner):
            return False
        (d / "job").write_text(job)  # stale takeover: re-read after a pause so two takers cannot both win
        time.sleep(3 + (hash(job) % 5))
        return (d / "job").read_text().strip() == job
    (d / "job").write_text(job)
    return True


def frontier(shard_list):
    """Furthest position a lock-unaware (old-code) shard job has started in its own list: a query with a run dir but
    no lock dir was started by that job. -1 if none."""
    pos = [i for i, q in enumerate(shard_list)
           if (C.DATA / "runs" / q["query_id"] / "index.json").exists() and not (QLOCKS / q["query_id"]).exists()]
    return max(pos) if pos else -1


def finish(qid, job, r):
    d = QLOCKS / qid
    if (d / "job").exists() and (d / "job").read_text().strip() == job and not r.get("error"):
        (d / "done").write_text(json.dumps({"job": job, "t": now_iso()}))


async def main(args):
    if args.queries_file:  # phase 2: base-only runs on another query set; every job walks the whole list (locks)
        from causaltrace.io_utils import read_jsonl
        allq = read_jsonl(Path(args.queries_file))
        r = (args.rotate * len(allq)) // max(args.num_shards, 1)
        queries = allq[r:] + allq[:r]
    else:
        queries = build_queries()
    if args.queries_file:
        sel, with_sham = queries, False
        batch = f"{Path(args.queries_file).stem}__{C.SYSTEM['name']}__rot{args.rotate}"
    elif args.pilot:
        sel = [q for q in queries if q["pilot"]]
        with_sham, batch = True, "pilot"
    elif args.query_ids:
        ids = args.query_ids.split(",")
        sel = [q for q in queries if q["query_id"] in ids]
        with_sham, batch = args.sham, "adhoc"
    elif args.steal_from:
        # interleave the listed shards' queries, each taken from the BACK (the shard's own job works from the front)
        lists = [[q for i, q in enumerate(queries) if i % args.num_shards == int(s) and not q["pilot"]][::-1]
                 for s in args.steal_from.split(",")]
        sel = [l[j] for j in range(max(map(len, lists))) for l in lists if j < len(l)]
        if args.own is not None:  # own shard first, front to back (continues its in-progress queries), then the rest
            own = [q for i, q in enumerate(queries) if i % args.num_shards == args.own and not q["pilot"]]
            sel = own + [q for q in sel if q not in own]
        # guarded shards run old code that ignores locks: only take queries far beyond that job's frontier
        guard = {int(s): l[::-1] for s, l in zip(args.steal_from.split(","), lists)
                 if args.steal_guard and s in args.steal_guard.split(",")}
        with_sham, batch = args.sham, f"steal{args.steal_from.replace(',', '-')}of{args.num_shards:03d}"
    else:
        sel = [q for i, q in enumerate(queries) if i % args.num_shards == args.shard and not q["pilot"]]
        with_sham, batch = args.sham, f"shard{args.shard:03d}of{args.num_shards:03d}"
    if args.limit:
        sel = sel[: args.limit]
    from causaltrace.agent import Harness
    from causaltrace.generate import process_query
    h = Harness()
    mpath = write_manifest(f"gen_{batch}", {"queries": [q["query_id"] for q in sel], "with_sham": with_sham,
                                            "base_only": args.base_only, "runs_dir": C.RUNS_DIR, "system": C.SYSTEM})
    jobtag = slurm_info().get("SLURM_JOB_ID") or "nojob"
    log = C.DATA / "logs" / f"gen_{batch}_{jobtag}_{int(time.time())}.jsonl"
    print(f"manifest {mpath}\nlog {log}\n{len(sel)} queries, sham={with_sham}", flush=True)
    sem = asyncio.Semaphore(C.CONCURRENCY["runs_per_job"])
    qsem = asyncio.Semaphore(C.CONCURRENCY["queries_in_flight"])

    use_locks = jobtag != "nojob"
    guard = guard if args.steal_from else {}
    gpos = {q["query_id"]: (s, i) for s, l in guard.items() for i, q in enumerate(l)}

    async def one(q):
        async with qsem:
            if q["query_id"] in gpos:
                s, i = gpos[q["query_id"]]
                f = frontier(guard[s])
                if i <= f + args.steal_margin and not (QLOCKS / q["query_id"]).exists():
                    print(json.dumps({"query_id": q["query_id"], "skip": "near_frontier", "pos": i, "frontier": f}),
                          flush=True)
                    return {"query_id": q["query_id"], "skip": "near_frontier"}
            if use_locks and not claim(q["query_id"], jobtag):
                print(json.dumps({"query_id": q["query_id"], "skip": "locked_or_done"}), flush=True)
                return {"query_id": q["query_id"], "skip": "locked_or_done"}
            try:
                r = await process_query(h, q, sem, log, with_sham, base_only=args.base_only)
            except Exception as ex:
                import traceback
                r = {"query_id": q["query_id"], "error": f"{type(ex).__name__}: {ex}", "tb": traceback.format_exc()}
                with open(log, "a") as f:
                    f.write(json.dumps({"t": now_iso(), "ev": "query_error", **r}) + "\n")
            if use_locks:
                finish(q["query_id"], jobtag, r)
            print(json.dumps({k: v for k, v in r.items() if k != "tb"}), flush=True)
            print(f"tool cache stats: {h.cache.stats}", flush=True)
            return r

    res = await asyncio.gather(*[one(q) for q in sel])
    if use_locks:  # sweep: a query skipped because another job held it, whose job has since died, is redone here
        again = [q for q, r in zip(sel, res) if r.get("skip") == "locked_or_done"
                 and not (QLOCKS / q["query_id"] / "done").exists()]
        if again:
            print(f"sweep {len(again)} queries", flush=True)
            res += await asyncio.gather(*[one(q) for q in again])
    print("DONE", json.dumps({"n": len(res), "cache": h.cache.stats}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--query-ids", default=None)
    ap.add_argument("--steal-from", default=None, help="comma-separated shard ids (with --num-shards)")
    ap.add_argument("--own", type=int, default=None, help="with --steal-from: this shard's queries first, in order")
    ap.add_argument("--steal-guard", default=None, help="subset of --steal-from whose jobs ignore locks (old code)")
    ap.add_argument("--steal-margin", type=int, default=15, help="guarded shards: min distance beyond the frontier")
    ap.add_argument("--sham", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--queries-file", default=None, help="phase 2: jsonl of queries (query_id, question, ...)")
    ap.add_argument("--base-only", action="store_true", help="phase 2: only the base run per query")
    ap.add_argument("--rotate", type=int, default=0, help="with --queries-file: start at rotate/num_shards of the list")
    asyncio.run(main(ap.parse_args()))
    sys.stdout.flush()
    os._exit(0)
