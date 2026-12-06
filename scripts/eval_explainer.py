"""Explainer evaluation + the hour-12 gate (phase 2). Train env (sklearn/scipy), CPU.

Inputs : DATA/phase2/explainer/sites.jsonl and runs/<model>__fold_K/preds.jsonl (K=0..4) [+ __split_test]
Scores : P(influential) -> AUROC vs `influential`; pred_T1 -> Spearman vs T1; pred_T2 -> Spearman vs T2.
Baselines (decision-time): query-source similarity, -retrieval rank, logistic/ridge regression on simple features
           (rank, step, tool, n_sources, log length, similarity) fitted on the same folds. Reference only (NOT
           available when choosing an action): cited_in_base.
CIs    : cluster bootstrap over queries (2000 resamples), for each metric and for explainer - similarity.
Subsets: all sites; survey-flagged sources removed; per domain; the original test split.
Gate   : influence passes if AUROC(explainer) - AUROC(similarity) has CI lower bound > 0 (CV, all sites).
         T1 passes if Spearman(pred_T1, T1) CI lower bound > 0 and it beats similarity's Spearman.
         reward = pred_T1 if both pass; pred_T2 if only influence passes; none (stop RL) otherwise.
Writes DATA/phase2/explainer/eval__<model>.json and .md
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
EXP = DATA / "phase2" / "explainer"
B = 2000


def feats(r):
    return [r["rank_in_step"], r["step"], float(r["step_tool"] == "google_search"), r["n_sources_in_step"],
            np.log1p(r["source_len_words"]), r["sim_question"]]


def metric(name, y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    if name == "auroc":
        return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    return spearmanr(s, y)[0]


def boot(rows, scores, target, name, rng, ref=None):
    """Point estimate + 95% CI (cluster bootstrap over queries); with ref -> difference scores - ref."""
    qids = sorted({r["query_id"] for r in rows})
    by_q = {q: [i for i, r in enumerate(rows) if r["query_id"] == q] for q in qids}
    y = np.array([float(r[target]) for r in rows])
    s = np.asarray(scores, float); rf = None if ref is None else np.asarray(ref, float)
    f = (lambda ii: metric(name, y[ii], s[ii]) - (metric(name, y[ii], rf[ii]) if rf is not None else 0))
    est = f(np.arange(len(rows)))
    bs = []
    for _ in range(B):
        ii = np.concatenate([by_q[q] for q in rng.choice(qids, len(qids))])
        v = f(ii)
        if not np.isnan(v):
            bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(est=round(float(est), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), n=len(rows), n_q=len(qids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-4B-Base")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(EXP / "sites.jsonl")]
    by_id = {(r["query_id"], r["site_id"]): r for r in rows}
    preds = {}
    for k in range(5):
        p = EXP / "runs" / f"{a.model}__fold_{k}" / "preds.jsonl"
        for l in open(p):
            x = json.loads(l); preds[(x["query_id"], x["site_id"])] = x
    missing = [k for k in by_id if k not in preds]
    assert not missing, f"{len(missing)} sites without CV predictions"
    # baseline regressions on the same folds
    X = np.array([feats(r) for r in rows]); fold = np.array([r["fold"] for r in rows])
    lr_inf, lr_t1, lr_t2 = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(X[tr])
        lr_inf[te] = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), [rows[i]["influential"] for i in np.where(tr)[0]]).predict_proba(sc.transform(X[te]))[:, 1]
        lr_t1[te] = Ridge(1.0).fit(sc.transform(X[tr]), [rows[i]["T1"] for i in np.where(tr)[0]]).predict(sc.transform(X[te]))
        lr_t2[te] = Ridge(1.0).fit(sc.transform(X[tr]), [rows[i]["T2"] for i in np.where(tr)[0]]).predict(sc.transform(X[te]))
    for i, r in enumerate(rows):
        p = preds[(r["query_id"], r["site_id"])]
        r.update(ex_inf=p["pred_inf"], ex_t1=p["pred_T1"], ex_t2=p["pred_T2"], lr_inf=lr_inf[i], lr_t1=lr_t1[i],
                 lr_t2=lr_t2[i], neg_rank=-r["rank_in_step"], cited=float(r["cited_in_base"]))
    rng = np.random.default_rng(20261204)
    tasks = [("influential", "auroc", {"explainer": "ex_inf", "similarity": "sim_question", "neg_rank": "neg_rank",
                                         "features_logreg": "lr_inf", "cited_in_base (reference)": "cited"}),
             ("T1", "spearman", {"explainer": "ex_t1", "similarity": "sim_question", "neg_rank": "neg_rank",
                                 "features_ridge": "lr_t1", "cited_in_base (reference)": "cited"}),
             ("T2", "spearman", {"explainer": "ex_t2", "similarity": "sim_question", "neg_rank": "neg_rank",
                                 "features_ridge": "lr_t2", "cited_in_base (reference)": "cited"})]
    subsets = {"all (CV)": rows, "no survey-flagged (CV)": [r for r in rows if not r["survey_flag"]]}
    for dom in sorted({r["domain"] for r in rows}):
        subsets[f"domain: {dom} (CV)"] = [r for r in rows if r["domain"] == dom]
    res = {}
    for sname, sub in subsets.items():
        res[sname] = {}
        for target, mname, cols in tasks:
            res[sname][target] = {b: boot(sub, [r[c] for r in sub], target, mname, rng) for b, c in cols.items()}
            res[sname][target]["explainer - similarity"] = boot(sub, [r[cols["explainer"]] for r in sub], target, mname,
                                                                rng, ref=[r["sim_question"] for r in sub])
    # original test split (model trained on the train split only), if present
    tp = EXP / "runs" / f"{a.model}__split_test" / "preds.jsonl"
    if tp.exists() and "finished" in json.loads((tp.parent / "config.json").read_text()):  # skip while still running
        tpred = {(x["query_id"], x["site_id"]): x for x in map(json.loads, open(tp))}
        sub = [dict(r, ex_inf=tpred[k]["pred_inf"], ex_t1=tpred[k]["pred_T1"], ex_t2=tpred[k]["pred_T2"])
               for r in rows for k in [(r["query_id"], r["site_id"])] if k in tpred]
        res["test split (train-split model)"] = {}
        for target, mname, cols in tasks:
            cols = {b: c for b, c in cols.items() if not c.startswith("lr_")}
            res["test split (train-split model)"][target] = {b: boot(sub, [r[c] for r in sub], target, mname, rng)
                                                             for b, c in cols.items()}
    allr = res["all (CV)"]
    pass_inf = allr["influential"]["explainer - similarity"]["lo"] > 0
    pass_t1 = allr["T1"]["explainer"]["lo"] > 0 and allr["T1"]["explainer"]["est"] > allr["T1"]["similarity"]["est"]
    gate = dict(pass_influence=bool(pass_inf), pass_T1=bool(pass_t1),
                reward=("pred_T1" if pass_inf and pass_t1 else "pred_T2" if pass_inf else None),
                decision=("RL continues with reward pred_T1" if pass_inf and pass_t1 else
                          "RL continues with reward pred_T2" if pass_inf else "STOP RL: measurement paper"))
    out = dict(model=a.model, n_sites=len(rows), gate=gate, results=res)
    (EXP / f"eval__{a.model}.json").write_text(json.dumps(out, indent=1))
    md = [f"# Explainer evaluation: {a.model}", "", f"**Gate:** {gate['decision']} "
          f"(influence pass={gate['pass_influence']}, T1 pass={gate['pass_T1']})", ""]
    for sname, r in res.items():
        md += [f"## {sname}", "", "| target | scorer | estimate | 95% CI | n sites / queries |", "|---|---|---|---|---|"]
        for target in r:
            for b, v in r[target].items():
                md.append(f"| {target} | {b} | {v['est']:.3f} | [{v['lo']:.3f}, {v['hi']:.3f}] | {v['n']} / {v['n_q']} |")
        md.append("")
    (EXP / f"eval__{a.model}.md").write_text("\n".join(md))
    print("\n".join(md[:3])); print(json.dumps(gate))


if __name__ == "__main__":
    main()
