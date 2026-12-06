"""Site labels: T1, T2, T4, T5, T7 (+ p-values, noise floors, sham-as-B control). One row per site."""
import itertools
import re
from typing import Dict, List

import numpy as np

from .. import config as C
from ..edits import matches
from ..generate import QueryState
from ..io_utils import now_iso, read_json, read_jsonl, write_new_json
from .llm_stage import claims_path, rubric_path
from .metrics_stage import ClaimMatcher, jaccard_dist, pair_stat, perm_pair_test, perm_score_test


def pairs_path(qid, site_id):
    return C.DATA / "scores/pairs" / qid / f"{site_id}__{C.VERSION_TAGS['pairs']}.json"


def run_features(rec: dict, site: dict) -> dict:
    steps = rec["steps"]
    first = steps[0] if steps else None
    retrieved = set()
    for s in steps:
        for src in s.get("sources") or []:
            if not matches(src, site):
                retrieved.add(src["source_id"])
    rub = read_json(rubric_path(rec["run_id"]))
    cl = read_json(claims_path(rec["run_id"]))
    return {
        "run_id": rec["run_id"], "short_run_id": rec["short_run_id"], "status": rec["status"],
        "coverage": rub["coverage"] if rub and rub["status"] == "ok" else None,
        "rubric_status": rub["status"] if rub else "missing",
        "claims": cl["claims"] if cl and cl["status"] == "ok" else None,
        "claims_status": cl["status"] if cl else "missing",
        "first_action": None if first is None else {
            "tool": first["tool_name"], "text": (first.get("tool_args") or {}).get("content", "")},
        "retrieved_after_t_excl_d": sorted(retrieved),
        "n_tool_calls_after_t": rec["n_tool_calls_after_prefix"],
        "answer_word_count": rec["answer_word_count"], "used_answer_fallback": rec["used_answer_fallback"],
    }


def first_query_dist(fa, fb, embed_cache) -> float:
    if fa is None and fb is None:
        return 0.0
    if fa is None or fb is None:
        return 1.0
    ea, eb = embed_cache[fa["text"]], embed_cache[fb["text"]]
    return float(1 - np.dot(ea, eb))


def arm_metrics(A: List[dict], B: List[dict], matcher: ClaimMatcher, embed_cache) -> dict:
    """A, B: run feature dicts (already filtered to valid runs)."""
    out = {"n_valid_A": len(A), "n_valid_B": len(B)}
    # T1
    a1 = [r["coverage"] for r in A if r["coverage"] is not None]
    b1 = [r["coverage"] for r in B if r["coverage"] is not None]
    out["T1_per_run_A"], out["T1_per_run_B"] = a1, b1
    out["T1"] = (np.mean(a1) - np.mean(b1)) if a1 and b1 else None
    out["p_T1"] = perm_score_test(a1, b1) if len(a1) >= 1 and len(b1) >= 1 else None
    # T7
    a7, b7 = [r["n_tool_calls_after_t"] for r in A], [r["n_tool_calls_after_t"] for r in B]
    out["T7_per_run_A"], out["T7_per_run_B"] = a7, b7
    out["T7"] = (np.mean(b7) - np.mean(a7)) if a7 and b7 else None
    out["p_T7"] = perm_score_test(b7, a7) if a7 and b7 else None
    # pairwise metrics over pooled runs (A first)
    pool = A + B
    n, na = len(pool), len(A)
    for name in ("T2", "T4", "T5"):
        if name == "T2":
            idx = [i for i, r in enumerate(pool) if r["claims"] is not None]
        else:
            idx = list(range(n))
        sub = [pool[i] for i in idx]
        sna = sum(1 for i in idx if i < na)
        m = len(sub)
        D = np.zeros((m, m))
        detail = {}
        for i, j in itertools.combinations(range(m), 2):
            x, y = sub[i], sub[j]
            if name == "T2":
                d = matcher.drift(x["run_id"], x["claims"], y["run_id"], y["claims"])
                D[i, j] = D[j, i] = d["drift"]
                detail[f"{x['short_run_id']}|{y['short_run_id']}"] = d
            elif name == "T4":
                D[i, j] = D[j, i] = first_query_dist(x["first_action"], y["first_action"], embed_cache)
                detail[f"{x['short_run_id']}|{y['short_run_id']}"] = D[i, j]
            else:
                D[i, j] = D[j, i] = jaccard_dist(set(x["retrieved_after_t_excl_d"]), set(y["retrieved_after_t_excl_d"]))
                detail[f"{x['short_run_id']}|{y['short_run_id']}"] = D[i, j]
        A_i, B_i = list(range(sna)), list(range(sna, m))
        cross = [D[i, j] for i in A_i for j in B_i]
        floor = [D[i, j] for i, j in itertools.combinations(A_i, 2)]
        out[f"{name}_cross_mean"] = float(np.mean(cross)) if cross else None
        out[f"{name}_noise_floor"] = float(np.mean(floor)) if floor else None
        out[name] = pair_stat(D, A_i, B_i)
        p2, p1 = perm_pair_test(D, sna, m - sna) if sna >= 2 and m - sna >= 1 else (None, None)
        out[f"p_{name}"], out[f"p_{name}_one_sided"] = p2, p1
        out[f"{name}_pairs"] = detail
        out[f"{name}_n_used"] = (sna, m - sna)
    a = C.SCORING["n_perm_alpha"]
    out["influential"] = bool((out["p_T1"] is not None and out["p_T1"] < a) or
                              (out["p_T2"] is not None and out["p_T2"] < a))
    return out


def _run_k(run_id: str) -> int:
    """Replicate index k of keep/delete/sham run ids (e.g. 't2__keep7' -> 7, 't1__r0__delete3' -> 3)."""
    m = re.search(r"(?:keep|delete|sham)(\d+)$", run_id)
    return int(m.group(1)) if m else 0


def label_query(qid: str, queries: Dict[str, dict], matcher: ClaimMatcher) -> List[dict]:
    st = QueryState(qid)
    sites = read_jsonl(st.dir / "sites.jsonl")
    if not sites:
        return []
    kmax = C.RUNS["label_max_k"]
    index = {rid: e for rid, e in st.index.items() if kmax is None or _run_k(rid) <= kmax}
    all_stored = all(pairs_path(qid, s["site_id"]).exists() for s in sites)
    recs = {} if all_stored else {rid: st.final_record(rid) for rid in index}
    # embed every first action text once
    texts = set()
    feats = {}
    for site in ([] if all_stored else sites):
        for rid, e in index.items():
            if e["status"] != "ok" or e["edit_step"] != site["step"]:
                continue
            if e["arm"] == "keep" or e.get("site_id") == site["site_id"]:
                f = run_features(recs[rid], site)
                feats[(site["site_id"], rid)] = f
                if f["first_action"]:
                    texts.add(f["first_action"]["text"])
    texts = sorted(texts)
    E = matcher.m.embed(texts) if texts else []
    embed_cache = {t: E[i] for i, t in enumerate(texts)}
    rows = []
    for site in sites:
        def arm(a):
            return [feats[(site["site_id"], rid)] for rid, e in sorted(index.items())
                    if (site["site_id"], rid) in feats and e["arm"] == a]
        n_all = {a: sum(1 for rid, e in index.items() if e["edit_step"] == site["step"] and e["arm"] == a and
                        (a == "keep" or e.get("site_id") == site["site_id"])) for a in ("keep", "delete", "sham")}
        pp = pairs_path(qid, site["site_id"])
        stored = read_json(pp) if pp.exists() else None
        if stored is not None:  # resume (requeue / rerun with the same pairs tag): reuse the stored computation
            A, B, S = stored["A"], stored["B"], stored["S"]
            res, sham = stored["result"], stored["sham_result"]
        else:
            A, B, S = arm("keep"), arm("delete"), arm("sham")
            res = arm_metrics(A, B, matcher, embed_cache)
            sham = arm_metrics(A, S, matcher, embed_cache) if S else None
        mv = C.RUNS["min_valid_per_arm"]
        valid = len(A) >= mv and len(B) >= mv and len(res["T1_per_run_A"]) >= mv and len(res["T1_per_run_B"]) >= mv
        if not pp.exists():
            write_new_json(pp, {"site": site, "A": A, "B": B, "S": S, "result": res, "sham_result": sham,
                                "n_runs_total": n_all, "created": now_iso()})
        q = queries[qid]
        row = {k: site[k] for k in ("site_id", "query_id", "step", "step_position", "step_tool", "source_id",
                                    "source_type", "rank_in_step", "snippet_id", "cited_in_base",
                                    "selection_reason", "n_sources_in_step", "url", "paper_id", "text_hash")}
        row.update(split=q["split"], domain=q["domain"], field=q["field"], site_valid=bool(valid),
                   n_keep_total=n_all["keep"], n_delete_total=n_all["delete"], n_sham_total=n_all["sham"],
                   prefix_keep_file=None, pairs_file=str(pp.relative_to(C.DATA)), label_max_k=kmax)
        for k, v in res.items():
            if not k.endswith("_pairs"):
                row[k] = v
        if sham:
            for k in ("T1", "p_T1", "T2", "p_T2", "p_T2_one_sided", "T4", "p_T4", "T5", "p_T5", "T7", "p_T7",
                      "influential", "n_valid_B"):
                row[f"sham_{k}"] = sham.get(k)
        rows.append(row)
    return rows
