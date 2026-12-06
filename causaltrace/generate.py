"""Per-query generation driver (spec sections 5-6), fully resumable.

Layout under DATA/runs/{query_id}/:
  attempts/{run_id}__attempt{n}.json   every attempt of every run, never overwritten (status ok|failed|timeout|no_answer)
  index.json                           run_id -> pointer to the final attempt (never a rename)
  prefixes/{sha1}.txt                  exact prompt strings continuations start from (keep + edited)
  sites.jsonl                          selected sites (written once)
  query_status.json                    base outcome / skip reason
"""
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as C
from .edits import Edit, edit_step_t_text
from .io_utils import (atomic_write_json, atomic_write_text, now_iso, read_json, read_jsonl, sha1, sha256,
                       slurm_info, write_jsonl_new, write_new_json)
from .sources import cited_ids

MAX_TOTAL_ATTEMPTS = 8  # hard cap including infrastructure failures


def is_infra(rec_or_entry) -> bool:
    r = rec_or_entry.get("failure_reason") or ""
    return r.startswith("llm_infra_error") or r.startswith("tool_infra_error")


def qdir(qid: str) -> Path:
    return C.DATA / C.RUNS_DIR / qid


def seed_for(qid: str, run_id: str, attempt: int) -> int:
    return int(sha256(f"{qid}|{run_id}|{attempt}")[:8], 16) & 0x7FFFFFFF


class QueryState:
    def __init__(self, qid: str):
        self.qid = qid
        self.dir = qdir(qid)
        (self.dir / "attempts").mkdir(parents=True, exist_ok=True)
        self.index: Dict[str, Any] = read_json(self.dir / "index.json", {}) or {}

    def attempts(self, run_id: str) -> List[Path]:
        return sorted(self.dir.glob(f"attempts/{run_id}__attempt*.json"),
                      key=lambda p: int(p.stem.rsplit("attempt", 1)[1]))

    def save_index(self):
        atomic_write_json(self.dir / "index.json", self.index)

    def final_record(self, run_id: str) -> Optional[dict]:
        e = self.index.get(run_id)
        return read_json(self.dir / e["file"]) if e else None


def event(log_path: Path, **kw):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps({"t": now_iso(), **kw}) + "\n")


async def ensure_run(h, st: QueryState, q: dict, run_id: str, meta: dict, prefix: Optional[str], k: int,
                     edit_factory, sem: asyncio.Semaphore, log: Path, retry_pred=None) -> Optional[dict]:
    """Run until ok or max_attempts reached. Each attempt saved separately. Returns the final record."""
    e = st.index.get(run_id)
    if e and (e["status"] == "ok" or e.get("final")):
        return st.final_record(run_id)
    n = len(st.attempts(run_id))
    counted = e.get("n_counted_attempts", n) if e else 0
    rec = st.final_record(run_id) if e else None
    while counted < C.RUNS["max_attempts"] and n < MAX_TOTAL_ATTEMPTS:
        if rec is not None and retry_pred is not None and not retry_pred(rec):
            break
        n += 1
        seed = seed_for(st.qid, run_id, n)
        async with sem:
            event(log, ev="run_start", query_id=st.qid, run_id=run_id, attempt=n, seed=seed)
            rec = await h.run(q, run_id=f"{st.qid}__{run_id}", seed=seed, prefix=prefix, prefix_tool_calls=k,
                              edit=edit_factory() if edit_factory else None)
        rec.update(meta, short_run_id=run_id, attempt=n, slurm=slurm_info(),
                   prefix_file=f"prefixes/{sha1(prefix)}.txt" if prefix is not None else None)
        f = f"attempts/{run_id}__attempt{n}.json"
        write_new_json(st.dir / f, rec)
        if not is_infra(rec):
            counted += 1
        st.index[run_id] = {"file": f, "status": rec["status"], "n_attempts": n, "n_counted_attempts": counted,
                            "arm": meta.get("arm"),
                            "site_id": meta.get("site_id"), "edit_step": meta.get("edit_step"),
                            "failure_reason": rec.get("failure_reason"), "updated": now_iso()}
        st.save_index()
        event(log, ev="run_end", query_id=st.qid, run_id=run_id, attempt=n, status=rec["status"],
              reason=rec.get("failure_reason"), wall=round(rec["wall_seconds"], 1), steps=rec["n_tool_calls_after_prefix"],
              misses=rec["cache_misses"], words=rec["answer_word_count"])
        if rec["status"] == "ok":
            break
    if rec is not None and rec["status"] != "ok":
        st.index[run_id]["final"] = True  # stop retrying (e.g. base not retryable)
        st.save_index()
    return rec


# ------------------------------------------------------------------ site selection (spec 5)
def select_sites(q: dict, base: dict) -> Dict[str, Any]:
    S = C.SITES
    if base is None or base["status"] != "ok":
        return {"skip": f"base_not_ok: {base and base.get('failure_reason')}", "sites": []}
    if base["n_tool_calls_total"] < S["min_base_tool_calls"]:
        return {"skip": f"base_tool_calls<{S['min_base_tool_calls']} ({base['n_tool_calls_total']})", "sites": []}
    if not base["final_answer_text"].strip():
        return {"skip": "base_no_answer", "sites": []}
    rng = random.Random(f"sites|{q['query_id']}")
    cited = cited_ids(base["final_answer_text"])
    seen_ids, seen_hashes = set(), set()
    eligible = []
    for stp in base["steps"]:
        srcs = stp.get("sources") or []
        first = [s for s in srcs if s["source_id"] not in seen_ids and s["text_hash"] not in seen_hashes]
        for s in srcs:
            seen_ids.add(s["source_id"])
            seen_hashes.add(s["text_hash"])
        if stp["kind"] in ("s2", "serper") and len(srcs) >= S["min_sources_in_step"] and first:
            eligible.append((stp, first))
    if not eligible:
        return {"skip": "no_eligible_steps", "sites": []}
    if len(eligible) > S["max_edit_steps"]:
        idx = sorted({0, len(eligible) // 2, len(eligible) - 1})
        chosen = [eligible[i] for i in idx]
        labels = ["early", "middle", "late"]
    else:
        chosen = eligible
        labels = ["early", "middle", "late"][: len(chosen)] if len(chosen) == 3 else \
            (["early", "late"] if len(chosen) == 2 else ["only"])
    picks_per_step = []
    for (stp, first), lab in zip(chosen, labels):
        pool = list(first)
        picks = []
        c = [s for s in pool if s["snippet_id"] in cited]
        if c:
            s = rng.choice(c); picks.append((s, "cited")); pool.remove(s)
        u = [s for s in pool if s["snippet_id"] not in cited]
        if u:
            s = rng.choice(u); picks.append((s, "uncited")); pool.remove(s)
        if pool and len(picks) < S["max_sources_per_step"]:
            s = rng.choice(pool); picks.append((s, "random")); pool.remove(s)
        picks_per_step.append((stp, lab, picks))
    total = sum(len(p) for _, _, p in picks_per_step)
    # cap at max_sites_per_query by dropping "random" picks from the latest steps first
    for stp, lab, picks in reversed(picks_per_step):
        while total > S["max_sites_per_query"] and any(r == "random" for _, r in picks):
            picks.remove(next(x for x in picks if x[1] == "random")); total -= 1
    sites = []
    for stp, lab, picks in picks_per_step:
        for s, reason in picks:
            sites.append(dict(
                site_id=f"t{stp['step']}__r{s['rank']}", query_id=q["query_id"], step=stp["step"], step_position=lab,
                step_tool=stp["tool_name"], source_id=s["source_id"], text_hash=s["text_hash"], source_type=s["type"],
                rank_in_step=s["rank"], snippet_id=s["snippet_id"], text=s["text"], title=s["title"], url=s["url"],
                canonical_url=s["canonical_url"], paper_id=s["paper_id"], cited_in_base=s["snippet_id"] in cited,
                selection_reason=reason, n_sources_in_step=len(stp["sources"]), split=q["split"],
                domain=q["domain"], field=q["field"]))
    return {"skip": None, "sites": sites, "n_eligible_steps": len(eligible)}


# ------------------------------------------------------------------ prefixes
def build_prefixes(h, q: dict, base: dict, sites: List[dict]):
    """keep prefix per edit step and edited prefix per site; all verified against the base context."""
    from .agent import DocumentToolOutput
    base_prompt = h.base_prompt(q["question"])
    segs = base["segments"]
    full_ctx = base_prompt + "".join(s["text"] for s in segs)
    out = {"keep": {}, "site": {}}
    for t in sorted({s["step"] for s in sites}):
        idx = next(i for i, s in enumerate(segs) if s["type"] == "tool" and s.get("step") == t)
        pk = base_prompt + "".join(s["text"] for s in segs[: idx + 1])
        assert full_ctx.startswith(pk)
        out["keep"][t] = (pk, idx)
    stp_by_t = {s["step"]: s for s in base["steps"]}
    tool_by_name = {"snippet_search": h.wf.search_tool, "google_search": h.wf.search_tool2}
    for site in sites:
        t = site["step"]
        pk, idx = out["keep"][t]
        stp = stp_by_t[t]
        obj = DocumentToolOutput.model_validate(stp["output_obj"])
        parser = tool_by_name[stp["tool_name"]].tool_parser
        edited, removed = edit_step_t_text(parser, obj, stp["sources"], stp["tool_output_text"], [site["snippet_id"]])
        assert removed and edited != stp["tool_output_text"]
        sham_text, _ = edit_step_t_text(parser, obj, stp["sources"], stp["tool_output_text"], [])
        assert sham_text == stp["tool_output_text"]
        prefix_before = base_prompt + "".join(s["text"] for s in segs[:idx])
        out["site"][site["site_id"]] = {"delete": prefix_before + edited, "sham": prefix_before + sham_text}
        assert out["site"][site["site_id"]]["sham"] == pk
    return out


def save_prefix(st: QueryState, text: str) -> str:
    h = sha1(text)
    atomic_write_text(st.dir / "prefixes" / f"{h}.txt", text, overwrite=False)
    return h


# ------------------------------------------------------------------ one query
async def process_query(h, q: dict, sem: asyncio.Semaphore, log: Path, with_sham: bool, base_only: bool = False) -> dict:
    st = QueryState(q["query_id"])
    t0 = time.time()

    def base_retryable(rec):  # retry only infrastructure failures, never selection-relevant outcomes
        r = rec.get("failure_reason") or ""
        return rec["status"] == "timeout" or (rec["status"] == "failed" and r != "context_overflow")
    # note: infra failures (replica preempted, tool outage) never count toward max_attempts

    base = await ensure_run(h, st, q, "base", {"arm": "base", "site_id": None, "edit_step": None,
                                               "parent_run_id": None}, None, 0, None, sem, log, base_retryable)
    if base_only:  # phase 2: evaluation runs / DPO state runs (no sites, no continuations)
        summ = {"query_id": q["query_id"], "base_only": True, "status": base and base["status"],
                "system": C.SYSTEM["name"], "wall_s": time.time() - t0}
        event(log, ev="query_done", **summ)
        return summ
    sites_path = st.dir / "sites.jsonl"
    status_path = st.dir / "query_status.json"
    if sites_path.exists():
        sites = read_jsonl(sites_path)
        sel = read_json(status_path, {})
    else:
        sel = select_sites(q, base)
        sites = sel["sites"]
        meta = {k: v for k, v in sel.items() if k != "sites"}
        meta.update(query_id=q["query_id"], base_status=base and base["status"], decided=now_iso(),
                    n_sites=len(sites))
        atomic_write_json(status_path, meta)
        if sites:
            write_jsonl_new(sites_path, sites)
    if not sites:
        event(log, ev="query_skip", query_id=q["query_id"], reason=sel.get("skip"))
        return {"query_id": q["query_id"], "skip": sel.get("skip")}

    pre = build_prefixes(h, q, base, sites)
    jobs = []
    for t, (pk, _) in pre["keep"].items():
        save_prefix(st, pk)
        for k in range(1, C.RUNS["k_keep"] + 1):
            jobs.append(ensure_run(h, st, q, f"t{t}__keep{k}",
                                   {"arm": "keep", "site_id": None, "edit_step": t, "parent_run_id": "base"},
                                   pk, t, None, sem, log))
    for site in sites:
        t = site["step"]
        target = dict(site)
        d_pref = pre["site"][site["site_id"]]["delete"]
        save_prefix(st, d_pref)
        for k in range(1, C.RUNS["k_delete"] + 1):
            jobs.append(ensure_run(h, st, q, f"{site['site_id']}__delete{k}",
                                   {"arm": "delete", "site_id": site["site_id"], "edit_step": t,
                                    "parent_run_id": "base"}, d_pref, t,
                                   (lambda tg=target, sid=site["site_id"]: Edit("delete", tg, sid)), sem, log))
        if with_sham:
            s_pref = pre["site"][site["site_id"]]["sham"]
            for k in range(1, C.RUNS["k_sham"] + 1):
                jobs.append(ensure_run(h, st, q, f"{site['site_id']}__sham{k}",
                                       {"arm": "sham", "site_id": site["site_id"], "edit_step": t,
                                        "parent_run_id": "base"}, s_pref, t,
                                       (lambda sid=site["site_id"]: Edit("sham", None, sid)), sem, log))
    await asyncio.gather(*jobs)
    summ = {"query_id": q["query_id"], "n_sites": len(sites), "n_runs": len(jobs) + 1,
            "statuses": {}, "wall_s": time.time() - t0}
    for rid, e in st.index.items():
        summ["statuses"][e["status"]] = summ["statuses"].get(e["status"], 0) + 1
    event(log, ev="query_done", **summ)
    return summ
