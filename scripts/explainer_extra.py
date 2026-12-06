"""Extra explainer analyses (phase 2, 2026-12-05). Train env, CPU. Uses the existing out-of-fold predictions only.

1. Incremental value: logistic regression on the decision-time features vs the same features + the explainer's
   out-of-fold logit(P(influential)), both fitted on the same 5 folds (the explainer score of a test-fold site comes
   from a model that never saw that fold). AUROC difference with a query-clustered bootstrap.
   Same for T2 with ridge (Spearman).
2. Strata: AUROC of explainer vs similarity vs feature model within cited-in-base / uncited sources, and by step
   position (reference: does the explainer only find cited sources?).
3. Partial Spearman of explainer pred_T2 with T2 given the features (residualized on the training folds).
Writes DATA/phase2/explainer/extra__<model>.{json,md}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_explainer import EXP, boot, feats  # noqa: E402


def cv_fit(X, y, fold, kind):
    out = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(X[tr])
        if kind == "logreg":
            out[te] = LogisticRegression(max_iter=4000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        else:
            out[te] = Ridge(1.0).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-4B-Base")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(EXP / "sites.jsonl")]
    preds = {}
    for k in range(5):
        for l in open(EXP / "runs" / f"{a.model}__fold_{k}" / "preds.jsonl"):
            x = json.loads(l); preds[(x["query_id"], x["site_id"])] = x
    for r in rows:
        p = preds[(r["query_id"], r["site_id"])]
        r.update(ex_inf=p["pred_inf"], ex_t2=p["pred_T2"], ex_t1=p["pred_T1"])
    X = np.array([feats(r) for r in rows]); fold = np.array([r["fold"] for r in rows])
    yi = np.array([float(r["influential"]) for r in rows]); y2 = np.array([r["T2"] for r in rows])
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xe = np.column_stack([X, lg(np.array([r["ex_inf"] for r in rows]))])
    X2 = np.column_stack([X, np.array([r["ex_t2"] for r in rows])])
    f_inf, fe_inf = cv_fit(X, yi, fold, "logreg"), cv_fit(Xe, yi, fold, "logreg")
    f_t2, fe_t2 = cv_fit(X, y2, fold, "ridge"), cv_fit(X2, y2, fold, "ridge")
    for i, r in enumerate(rows):
        r.update(f_inf=f_inf[i], fe_inf=fe_inf[i], f_t2=f_t2[i], fe_t2=fe_t2[i])
    rng = np.random.default_rng(20261205)
    res = {"incremental": {
        "influential AUROC features": boot(rows, f_inf, "influential", "auroc", rng),
        "influential AUROC features+explainer": boot(rows, fe_inf, "influential", "auroc", rng),
        "influential AUROC explainer alone": boot(rows, [r["ex_inf"] for r in rows], "influential", "auroc", rng),
        "influential AUROC (features+explainer) - features": boot(rows, fe_inf, "influential", "auroc", rng, ref=f_inf),
        "influential AUROC explainer - features": boot(rows, [r["ex_inf"] for r in rows], "influential", "auroc", rng,
                                                       ref=f_inf),
        "T2 Spearman features": boot(rows, f_t2, "T2", "spearman", rng),
        "T2 Spearman features+explainer": boot(rows, fe_t2, "T2", "spearman", rng),
        "T2 Spearman (features+explainer) - features": boot(rows, fe_t2, "T2", "spearman", rng, ref=f_t2),
    }}
    # partial Spearman: residualize ranks of ex_t2 and T2 on features (CV ridge), then correlate residuals
    from scipy.stats import rankdata
    re_ = rankdata([r["ex_t2"] for r in rows]) - cv_fit(X, rankdata([r["ex_t2"] for r in rows]), fold, "ridge")
    ry = rankdata(y2) - cv_fit(X, rankdata(y2), fold, "ridge")
    for i, r in enumerate(rows):
        r.update(_re=re_[i], _ry=ry[i])
    res["partial"] = {"Spearman(pred_T2, T2 | features), rank residuals":
                      boot([dict(r, T2r=r["_ry"]) for r in rows], [r["_re"] for r in rows], "T2r", "spearman", rng)}
    strata = {"cited in base": [r for r in rows if r["cited_in_base"]],
              "not cited in base": [r for r in rows if not r["cited_in_base"]]}
    for pos in sorted({r.get("step_position") for r in rows if r.get("step_position")}):
        strata[f"step {pos}"] = [r for r in rows if r.get("step_position") == pos]
    for tool in sorted({r["step_tool"] for r in rows}):
        strata[f"tool {tool}"] = [r for r in rows if r["step_tool"] == tool]
    res["strata"] = {}
    for name, sub in strata.items():
        res["strata"][name] = {
            "base rate": round(float(np.mean([r["influential"] for r in sub])), 3),
            "explainer": boot(sub, [r["ex_inf"] for r in sub], "influential", "auroc", rng),
            "similarity": boot(sub, [r["sim_question"] for r in sub], "influential", "auroc", rng),
            "features_logreg": boot(sub, [r["f_inf"] for r in sub], "influential", "auroc", rng),
            "explainer - similarity": boot(sub, [r["ex_inf"] for r in sub], "influential", "auroc", rng,
                                           ref=[r["sim_question"] for r in sub])}
    (EXP / f"extra__{a.model}.json").write_text(json.dumps(res, indent=1))
    md = [f"# Explainer extra analyses: {a.model}", ""]
    for sec, d in res.items():
        md += [f"## {sec}", "", "| item | estimate | 95% CI | n / queries |", "|---|---|---|---|"]
        for k, v in d.items():
            if isinstance(v, dict) and "est" in v:
                md.append(f"| {k} | {v['est']:.3f} | [{v['lo']:.3f}, {v['hi']:.3f}] | {v['n']} / {v['n_q']} |")
            else:
                for kk, vv in v.items():
                    if isinstance(vv, dict):
                        md.append(f"| {k}: {kk} | {vv['est']:.3f} | [{vv['lo']:.3f}, {vv['hi']:.3f}] | {vv['n']} / {vv['n_q']} |")
                    else:
                        md.append(f"| {k}: {kk} | {vv} | | |")
        md.append("")
    (EXP / f"extra__{a.model}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
