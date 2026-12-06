"""Oracle check analysis (phase 2, plan fixed in docs/PHASE2.md section 4b before any rollout). Train env, CPU.

Per candidate (item): rubric = mean coverage over its scored continuations; cite = mean over continuations of the
fraction of the candidate's ELIGIBLE sources cited in the final answer; also any-cite, answer words, tool calls.
Scorers (all decision-time, all computed before the rollouts): V_pred_T2 (the DPO reward), V_similarity,
V_pred_T1, V_features (ridge on the explainer's simple features -> T2, fitted on all 2,079 deletion sites, summed
over the candidate's eligible sources), and random.
Primary: mean within-state Spearman(scorer, outcome) over states with >= 3 candidates with an outcome and
non-constant values; state-clustered bootstrap 95% CI; paired differences vs similarity.
Also: top-vs-bottom gap (outcome of the scorer's best minus worst candidate per state).
Subsets (--subset; added 2026-12-05 after all Serper keys ran out of credits mid-rollout, so later continuations got
an error message for every google_search call): "clean_states" (primary after the outage: only states where no
scored continuation of any candidate had a tool error after the prefix, so all candidates of a state saw the same
tool environment), "clean_runs" (drop errored continuations only), "all" (everything; errors hit all candidates of a
state alike in expectation, so within-state comparisons stay fair but noisier).
Writes DATA/phase2/oracle/analysis[__<subset>].{json,md}
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
OR = DATA / "phase2" / "oracle"
DPO = DATA / "phase2" / "dpo"
EXP = DATA / "phase2" / "explainer"
TAG = "rubric_v1_gemini38flash"
B = 2000
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def cited(answer):
    from causaltrace.sources import cited_ids
    return cited_ids(answer or "")


def feat_model():
    from eval_explainer import feats
    rows = [json.loads(l) for l in open(EXP / "sites.jsonl")]
    X = np.array([feats(r) for r in rows]); y = np.array([r["T2"] for r in rows])
    sc = StandardScaler().fit(X)
    m = Ridge(1.0).fit(sc.transform(X), y)
    return lambda F: m.predict(sc.transform(np.asarray(F, float)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="clean_states", choices=["clean_states", "clean_runs", "all"])
    args = ap.parse_args()
    tp = OR / "tool_errors.json"
    terr = json.loads(tp.read_text()) if tp.exists() else {}
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    fm = feat_model()
    items = [json.loads(l) for l in open(OR / "items.jsonl")]
    idx_cache, cand_cache, score_cache = {}, {}, {}
    rng0 = np.random.default_rng(7)
    for it in items:
        qid, sid = it["query_id"], it["state_id"]
        if qid not in idx_cache:
            p = OR / "runs" / qid / "index.json"
            idx_cache[qid] = json.loads(p.read_text()) if p.exists() else {}
        if sid not in cand_cache:
            cand_cache[sid] = {c["cand"]: c for c in json.loads((DPO / "candidates" / f"{sid}.json").read_text())["candidates"]}
            score_cache[sid] = {r["cand"]: r for r in json.loads((DPO / "scores" / f"{sid}.json").read_text())["recs"]}
        c, sr = cand_cache[sid][it["cand"]], score_cache[sid][it["cand"]]
        # features scorer: same features as the explainer baseline, per eligible source, summed
        F = []
        for x, d in zip(c["sources"], sr["sources"]):
            if d["eligible"]:
                F.append([x.get("rank", 0), it["n_prior_tool_calls"] + 1, float(it["tool_name"] == "google_search"),
                          len(c["sources"]), np.log1p(len((x.get("text") or "").split())), d["sim"]])
        it["V_features"] = float(fm(F).sum()) if F else 0.0
        it["V_random"] = float(rng0.random())
        rub, cit, anyc, words, calls, n_ok = [], [], [], [], [], 0
        rub_by_r, n_err = {}, 0
        el = set(it["eligible_snippet_ids"])
        for r in range(it["rollouts"]):
            rid = f"or__{sid.split('__')[-1]}__c{it['cand']}__r{r}"
            e = idx_cache[qid].get(rid)
            if not e or e["status"] != "ok":
                continue
            if (terr.get(f"{qid}/{rid}") or {"n_err": 0})["n_err"] > 0:
                n_err += 1
                if args.subset != "all":
                    continue
            n_ok += 1
            rec = json.loads((OR / "runs" / qid / e["file"]).read_text())
            ci = cited(rec["final_answer_text"]) & el
            cit.append(len(ci) / max(len(el), 1)); anyc.append(float(bool(ci)))
            words.append(rec.get("answer_word_count") or 0); calls.append(rec.get("n_tool_calls_after_prefix") or 0)
            sp = OR / "scores" / "rubric" / f"{rec['run_id']}__{TAG}.json"
            if sp.exists():
                s = json.loads(sp.read_text())
                if s.get("status") == "ok" and s.get("coverage") is not None:
                    rub.append(s["coverage"]); rub_by_r[r] = s["coverage"]
        it.update(n_err=n_err, rub_by_r=rub_by_r, n_ok=n_ok, rubric=np.mean(rub) if rub else None, n_rubric=len(rub), cite=np.mean(cit) if cit else None,
                  any_cite=np.mean(anyc) if anyc else None, words=np.mean(words) if words else None,
                  calls=np.mean(calls) if calls else None)
    by_s = defaultdict(list)
    for it in items:
        by_s[it["state_id"]].append(it)
    n_states_all = len(by_s)
    if args.subset == "clean_states":
        by_s = {k: v for k, v in by_s.items() if not any(x["n_err"] for x in v)}
        items = [x for v in by_s.values() for x in v]
    scorers = ["V_pred_T2", "V_similarity", "V_pred_T1", "V_features", "V_random"]
    outcomes = ["rubric", "cite", "any_cite", "words", "calls"]
    # per-candidate table for figures (scores + outcomes + per-continuation rubric); output only
    sfx0 = "" if args.subset == "clean_states" else f"__{args.subset}"
    with open(OR / f"items_scored{sfx0}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps({k: it.get(k) for k in ["state_id", "query_id", "cand", "tool_name", "n_err", "n_ok",
                                                       "n_rubric", "rub_by_r"] + scorers + outcomes}, default=float) + "\n")
    # descriptive only (measured on the same continuations, not decision-time): is citing the candidate's sources,
    # answer length or tool use associated with the rubric within a state?
    DESC = ["cite", "words", "calls"]
    rng = np.random.default_rng(20261205)
    res = {"subset": args.subset, "n_states_before_subset": n_states_all, "n_items": len(items), "n_runs_ok": int(sum(it["n_ok"] for it in items)),
           "n_runs_rubric": int(sum(it["n_rubric"] for it in items)), "n_states": len(by_s), "results": {}}
    for out in outcomes:
        per_state = {}  # sid -> {scorer: (spearman, top-bottom gap)}
        for sid, its in by_s.items():
            its = [x for x in its if x[out] is not None]
            if len(its) < 3 or len({round(x[out], 9) for x in its}) < 2:
                continue
            y = np.array([x[out] for x in its])
            d = {}
            for sc in scorers + (DESC if out == "rubric" else []):
                v = np.array([x[sc] for x in its], float)
                if np.isnan(v).any() or len(set(np.round(v, 9))) < 2:
                    d[sc] = (np.nan, np.nan); continue
                d[sc] = (spearmanr(v, y)[0], y[np.argmax(v)] - y[np.argmin(v)])
            per_state[sid] = d
        sids = sorted(per_state)
        r = {"n_states": len(sids)}
        for sc in scorers + (DESC if out == "rubric" else []):
            for j, stat in enumerate(("spearman", "top_minus_bottom")):
                vals = np.array([per_state[s][sc][j] for s in sids])
                ok = ~np.isnan(vals)
                est = float(np.mean(vals[ok])) if ok.any() else np.nan
                bs = []
                for _ in range(B):
                    ii = rng.integers(0, len(sids), len(sids))
                    v = vals[ii]; v = v[~np.isnan(v)]
                    if len(v):
                        bs.append(v.mean())
                lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
                r[f"{sc} {stat}"] = dict(est=round(est, 4), lo=round(float(lo), 4), hi=round(float(hi), 4), n=int(ok.sum()))
        for sc in ("V_pred_T2", "V_features", "V_pred_T1"):
            a = np.array([per_state[s][sc][0] for s in sids]); b = np.array([per_state[s]["V_similarity"][0] for s in sids])
            ok = ~np.isnan(a) & ~np.isnan(b)
            a, b = a[ok], b[ok]
            bs = [np.mean((a - b)[ii]) for ii in (rng.integers(0, len(a), len(a)) for _ in range(B))] if len(a) else [np.nan]
            r[f"{sc} - V_similarity spearman"] = dict(est=round(float(np.mean(a - b)), 4) if len(a) else None,
                                                      lo=round(float(np.percentile(bs, 2.5)), 4),
                                                      hi=round(float(np.percentile(bs, 97.5)), 4), n=int(len(a)))
        res["results"][out] = r
    # reliability of the outcome itself: split-half (rollout 0 vs 1) within-state Spearman of candidate outcomes
    # noise of the outcome: within-state (demeaned) correlation of candidate rubric in rollout 0 vs rollout 1.
    # The between-candidate signal any scorer could find is bounded by this reliability.
    a0, a1 = [], []
    for sid, its in by_s.items():
        its = [x for x in its if 0 in x["rub_by_r"] and 1 in x["rub_by_r"]]
        if len(its) < 2:
            continue
        r0 = np.array([x["rub_by_r"][0] for x in its]); r1 = np.array([x["rub_by_r"][1] for x in its])
        a0 += list(r0 - r0.mean()); a1 += list(r1 - r1.mean())
    if len(a0) > 10:
        res["rubric_split_half_within_state_r"] = round(float(np.corrcoef(a0, a1)[0, 1]), 4)
        res["rubric_split_half_n_items"] = len(a0)
    suf = "" if args.subset == "clean_states" else f"__{args.subset}"
    (OR / f"analysis{suf}.json").write_text(json.dumps(res, indent=1, default=float))
    md = [f"# Oracle check analysis (subset: {args.subset}; states before subset {n_states_all})", "", f"items {res['n_items']}, ok runs {res['n_runs_ok']}, judged runs "
          f"{res['n_runs_rubric']}, states {res['n_states']}; rubric split-half within-state r = "
          f"{res.get('rubric_split_half_within_state_r')} (n={res.get('rubric_split_half_n_items')})", ""]
    for out, r in res["results"].items():
        md += [f"## outcome: {out} (states used: {r['n_states']})", "", "| scorer / statistic | estimate | 95% CI | n states |",
               "|---|---|---|---|"]
        for k, v in r.items():
            if isinstance(v, dict):
                md.append(f"| {k} | {v['est']} | [{v['lo']}, {v['hi']}] | {v['n']} |")
        md.append("")
    (OR / f"analysis{suf}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
