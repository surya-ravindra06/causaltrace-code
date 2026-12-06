"""Per-report LLM judging: T1 rubric coverage (official ResearchQA scorer logic) + T2 claim extraction.

Outputs (never overwritten; versioned by tag):
  DATA/scores/rubric/{run_id}__{tag}.json   per-item labels, coverage, every raw call
  DATA/scores/claims/{run_id}__{tag}.json   claims list, every raw call
Official semantics kept: batch_size 8; per batch up to 3 tries when the number of output lines != batch size;
if a batch still fails the item is SKIPPED (coverage = null, status=skipped). Only deviation (documented):
an output line that is not one of the five phrases also counts as a failed try (the official script would crash).
"""
import asyncio
import json
import re
from pathlib import Path
from typing import List

from .. import config as C
from ..io_utils import now_iso, read_json, write_new_json
from . import judge
from .prompts import RUBRIC_LABELS, claims_prompt, rubric_prompt, strip_cite_tags


def rubric_path(run_id):
    return C.DATA / "scores/rubric" / f"{run_id}__{C.VERSION_TAGS['rubric']}.json"


def claims_path(run_id):
    return C.DATA / "scores/claims" / f"{run_id}__{C.VERSION_TAGS['claims']}.json"


async def score_rubric(run_id: str, query: dict, answer: str) -> dict:
    p = rubric_path(run_id)
    if p.exists():
        return read_json(p)
    items = [r["rubric_item"] for r in query["rubric"]]
    bs = C.JUDGE["rubric_batch_size"]
    calls, judged, status, err = [], [], "ok", None
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        prompt = rubric_prompt(answer, batch)
        ok = False
        for tr in range(1, C.JUDGE["rubric_count_mismatch_tries"] + 1):
            try:
                res = await judge.call(prompt)
            except judge.JudgeInfraError as ex:
                status, err = "infra_error", str(ex)
                break
            lines = [s.strip() for s in res["text"].split("\n") if s.strip()]
            valid = len(lines) == len(batch) and all(l in RUBRIC_LABELS for l in lines)
            calls.append({"batch_start": i, "try": tr, "valid": valid, "n_lines": len(lines), **res})
            if valid:
                judged += [{"rubric": r, "label": l, "score_1to5": RUBRIC_LABELS[l],
                            "score_norm": (RUBRIC_LABELS[l] - 1) / 4} for r, l in zip(batch, lines)]
                ok = True
                break
        if status == "infra_error":
            break
        if not ok:
            status, err = "skipped", f"batch at {i} failed {C.JUDGE['rubric_count_mismatch_tries']} tries"
            break
    rec = {"run_id": run_id, "query_id": query["query_id"], "tag": C.VERSION_TAGS["rubric"], "judge": C.JUDGE,
           "answer_scored": answer, "n_rubric_items": len(items), "per_item": judged if status == "ok" else judged,
           "coverage": (sum(j["score_norm"] for j in judged) / len(judged)) if status == "ok" and judged else None,
           "status": status, "error": err, "calls": calls, "created": now_iso()}
    if status != "infra_error":  # infra errors are retried on the next scoring pass (not written)
        write_new_json(p, rec)
    return rec


def parse_claims(text: str):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    obj = json.loads(t)
    claims = obj["claims"]
    assert isinstance(claims, list)
    return [str(c).strip() for c in claims if str(c).strip()]


async def extract_claims(run_id: str, query_id: str, answer: str) -> dict:
    p = claims_path(run_id)
    if p.exists():
        return read_json(p)
    text_in = strip_cite_tags(answer)
    calls, claims, status, err = [], None, "ok", None
    for tr in range(1, 4):
        try:
            res = await judge.call(claims_prompt(text_in), json_mode=True)
        except judge.JudgeInfraError as ex:
            status, err = "infra_error", str(ex)
            break
        try:
            claims = parse_claims(res["text"])
            calls.append({"try": tr, "parsed": True, **res})
            break
        except Exception as ex:
            calls.append({"try": tr, "parsed": False, "parse_error": str(ex), **res})
    if status == "ok" and claims is None:
        status, err = "parse_failed", "3 unparseable responses"
    rec = {"run_id": run_id, "query_id": query_id, "tag": C.VERSION_TAGS["claims"], "judge": C.JUDGE,
           "input_text": text_in, "claims": claims, "n_claims": len(claims) if claims is not None else None,
           "status": status, "error": err, "calls": calls, "created": now_iso()}
    if status != "infra_error":
        write_new_json(p, rec)
    return rec


async def judge_runs(runs: List[dict], queries: dict, concurrency: int = 16):
    """runs: final ok records. Scores rubric + claims for each (skips existing)."""
    sem = asyncio.Semaphore(concurrency)
    stats = {"rubric": {}, "claims": {}}

    async def one(r):
        async with sem:
            q = queries[r["query_id"]]
            # both judge calls of a run in parallel (independent; lets batch mode put them in the same batch)
            a, b = await asyncio.gather(score_rubric(r["run_id"], q, r["final_answer_text"]),
                                        extract_claims(r["run_id"], r["query_id"], r["final_answer_text"]))
            stats["rubric"][a["status"]] = stats["rubric"].get(a["status"], 0) + 1
            stats["claims"][b["status"]] = stats["claims"].get(b["status"], 0) + 1

    await asyncio.gather(*[one(r) for r in runs])
    return stats
