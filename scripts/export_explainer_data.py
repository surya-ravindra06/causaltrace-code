"""Explainer dataset (phase 2) from the merged K=6 site labels. One record per site:
  inputs   : question, trajectory (keep prefix = base trajectory up to and including step t's tool output), source
  targets  : T1 (+ per-site sampling variance -> inverse-variance weight), T2, influential
  features : decision-time baseline features (rank, tool, step, length, query-source similarity) + reference-only
             cited_in_base, + survey-proxy flag (review-like title AND high source-rubric similarity)
  fold     : 5 folds grouped by source survey (all queries of one survey in one fold), deterministic
Writes DATA/phase2/explainer/sites.jsonl and meta.json. Run in the dr_agent env on a GPU node.
"""
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.data import load_queries  # noqa: E402
from causaltrace.explainer.fmt import is_review_title  # noqa: E402
from causaltrace.io_utils import read_jsonl  # noqa: E402
from causaltrace.scoring.metrics_stage import Models  # noqa: E402

N_FOLDS = 5
SURVEY_SIM_QUANTILE = 0.90


def L(x):
    if isinstance(x, str):
        return [float(v) for v in json.loads(x)]
    return [float(v) for v in (x if x is not None else [])]


def main():
    f = sorted(x for x in glob.glob(str(C.DATA / "labels" / "sites__all__*pairs_v1_k6__*.parquet"))
               if "__shard" not in x)[-1]  # the merged file (shard parts sort after it)
    d = pd.read_parquet(f)
    qs = {q["query_id"]: q for q in load_queries()}
    out_dir = C.DATA / "phase2" / "explainer"
    out_dir.mkdir(parents=True, exist_ok=True)
    site_text, base_segs = {}, {}
    for qid in d.query_id.unique():
        qd = C.DATA / "runs" / qid
        for s in read_jsonl(qd / "sites.jsonl"):
            site_text[(qid, s["site_id"])] = s
        idx = json.loads((qd / "index.json").read_text())
        base_segs[qid] = json.loads((qd / idx["base"]["file"]).read_text())["segments"]
    rows = []
    for _, r in d.iterrows():
        s = site_text[(r.query_id, r.site_id)]
        segs = base_segs[r.query_id]  # trajectory = base segments up to and including step t's tool output
        k = next(i for i, sg in enumerate(segs) if sg["type"] == "tool" and sg.get("step") == int(r.step))
        traj = "".join(sg["text"] for sg in segs[: k + 1])
        a, b = L(r.T1_per_run_A), L(r.T1_per_run_B)
        var = (np.var(a, ddof=1) / len(a) if len(a) > 1 else np.nan) + (np.var(b, ddof=1) / len(b) if len(b) > 1 else np.nan)
        q = qs[r.query_id]
        rows.append(dict(
            site_id=r.site_id, query_id=r.query_id, source_survey=q["source_survey"], split=r.split, domain=r.domain,
            question=q["question"], trajectory=traj, title=s.get("title") or "", text=s["text"],
            T1=float(r.T1), T1_var=float(var), T2=float(r.T2), influential=bool(r.influential),
            p_T1=float(r.p_T1), p_T2=float(r.p_T2),
            rank_in_step=int(r.rank_in_step), step=int(r.step), step_tool=r.step_tool,
            n_sources_in_step=int(r.n_sources_in_step), source_len_words=len((s["text"] or "").split()),
            cited_in_base=bool(r.cited_in_base), selection_reason=r.selection_reason,
            review_title=is_review_title(s.get("title") or ""),
            rubric_text=" ".join(x["rubric_item"] for x in q["rubric"]),
        ))
    # similarities (Qwen3-Embedding-0.6B, same model/pooling as the labels stage)
    m = Models()
    src = [((x["title"] + "\n") if x["title"] else "") + x["text"] for x in rows]
    e_src = m.embed(src)
    uq = sorted({x["question"] for x in rows})
    e_q = dict(zip(uq, m.embed(uq)))
    ur = sorted({x["rubric_text"] for x in rows})
    e_r = dict(zip(ur, m.embed(ur)))
    for x, e in zip(rows, e_src):
        x["sim_question"] = float(np.dot(e, e_q[x["question"]]))
        x["sim_rubric"] = float(np.dot(e, e_r[x["rubric_text"]]))
    thr = float(np.quantile([x["sim_rubric"] for x in rows], SURVEY_SIM_QUANTILE))
    for x in rows:
        x["survey_flag"] = bool(x["review_title"] and x["sim_rubric"] >= thr)
        del x["rubric_text"]
    # T1 inverse-variance weights (shrunk: tau = median variance), mean 1
    v = np.array([x["T1_var"] for x in rows])
    tau = float(np.nanmedian(v))
    w = 1.0 / (np.nan_to_num(v, nan=np.nanmax(v)) + tau)
    w = w / w.mean()
    for x, wi in zip(rows, w):
        x["T1_weight"] = float(wi)
    # grouped folds by source survey over ALL sites (CV); the original test split is also kept for reporting
    surveys = sorted({x["source_survey"] for x in rows})
    random.Random(20261204).shuffle(surveys)
    fold_of = {s: i % N_FOLDS for i, s in enumerate(surveys)}
    for x in rows:
        x["fold"] = fold_of[x["source_survey"]]
    with open(out_dir / "sites.jsonl", "w") as fh:
        for x in rows:
            fh.write(json.dumps(x) + "\n")
    meta = dict(labels_file=f, n=len(rows), n_folds=N_FOLDS, survey_sim_quantile=SURVEY_SIM_QUANTILE,
                survey_sim_threshold=thr, t1_weight_tau=tau,
                n_survey_flag=int(sum(x["survey_flag"] for x in rows)),
                n_review_title=int(sum(x["review_title"] for x in rows)),
                influential_rate_flagged=float(np.mean([x["influential"] for x in rows if x["survey_flag"]] or [np.nan])),
                influential_rate_unflagged=float(np.mean([x["influential"] for x in rows if not x["survey_flag"]])),
                fold_sizes={i: sum(x["fold"] == i for x in rows) for i in range(N_FOLDS)})
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
