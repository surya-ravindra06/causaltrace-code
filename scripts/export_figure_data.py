"""Export compact tables for paper figures + a full inventory of what is saved (phase 1 + phase 2). Train env, CPU.

  python scripts/export_figure_data.py      ->  DATA/phase2/figdata/
    inventory.json            runs / attempts / statuses / judge files / bytes per collection
    explainer_oof.csv         one row per deletion site: targets, features, out-of-fold explainer + baseline scores
    dpo_candidates.csv        one row per DPO candidate action: tool, #sources, #eligible, V under each reward
    dpo_sources.csv           one row per returned source of a search candidate: new / flag / eligible, sim, preds
    dpo_pairs.csv             one row per DPO pair (all sets): V chosen/rejected, #eligible, response lengths
    eval_per_question.csv     one row per (system, test_mini question): rubric, grounding, behaviour, domain
No text (questions, prefixes, answers) is exported; the trajectories stay in DATA/runs and DATA/phase2/*/runs.
"""
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
P2 = DATA / "phase2"
OUT = P2 / "figdata"
TAG = "rubric_v1_gemini38flash"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.name}: {len(rows)} rows", flush=True)


def tree_bytes(d):
    n, b = 0, 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                b += os.path.getsize(os.path.join(root, f)); n += 1
            except OSError:
                pass
    return n, b


def runs_inventory(rd):
    """rd/<qid>/index.json (run -> final attempt) + rd/<qid>/attempts/*.json"""
    st, n_q, n_att, n_missing_file = Counter(), 0, 0, 0
    arms = Counter()
    for q in sorted(os.listdir(rd)) if rd.exists() else []:
        qd = rd / q
        if not qd.is_dir():
            continue
        n_q += 1
        ad = qd / "attempts"
        if ad.exists():
            n_att += len(os.listdir(ad))
        ip = qd / "index.json"
        if ip.exists():
            for rid, e in json.loads(ip.read_text()).items():
                st[e.get("status")] += 1
                arms[rid.split("__")[0] if "__" in rid else rid.split("_")[0]] += 1
                if e.get("file") and not (qd / e["file"]).exists():
                    n_missing_file += 1
    n_files, nbytes = tree_bytes(rd) if rd.exists() else (0, 0)
    return dict(n_query_dirs=n_q, final_status=dict(st), n_runs=sum(st.values()), n_attempt_files=n_att,
                index_points_to_missing_file=n_missing_file, run_prefix_counts=dict(arms.most_common(12)),
                n_files=n_files, gb=round(nbytes / 1e9, 3))


def count_judged(d):
    if not d.exists():
        return {}
    c = Counter()
    for p in d.glob("*.json"):
        try:
            c[json.loads(p.read_text()).get("status")] += 1
        except Exception:
            c["unreadable"] += 1
    return dict(c)


def inventory():
    inv = {"phase1": {}, "phase2": {}}
    inv["phase1"]["runs"] = runs_inventory(DATA / "runs")
    for k in ("rubric", "claims"):
        inv["phase1"][f"scores_{k}"] = count_judged(DATA / "scores" / k)
    inv["phase1"]["scores_pairs_files"] = len(list((DATA / "scores" / "pairs").glob("*"))) if (DATA / "scores" / "pairs").exists() else 0
    inv["phase1"]["labels_files"] = sorted(p.name for p in (DATA / "labels").glob("*.parquet"))
    inv["phase1"]["tool_cache_files"] = tree_bytes(DATA / "cache")[0]
    for sysd in sorted((P2 / "eval").iterdir()):
        if sysd.is_dir() and (sysd / "runs").exists():
            e = runs_inventory(sysd / "runs")
            e["rubric_judged"] = count_judged(sysd / "scores" / "rubric")
            e["grounding_lines"] = sum(1 for _ in open(sysd / "grounding.jsonl")) if (sysd / "grounding.jsonl").exists() else 0
            inv["phase2"][f"eval/{sysd.name}"] = e
    inv["phase2"]["dpo_states"] = runs_inventory(P2 / "dpo_states" / "runs")
    inv["phase2"]["oracle"] = runs_inventory(P2 / "oracle" / "runs")
    inv["phase2"]["oracle"]["rubric_judged"] = count_judged(P2 / "oracle" / "scores" / "rubric")
    inv["phase2"]["dpo_candidate_files"] = len(list((P2 / "dpo" / "candidates").glob("*.json")))
    inv["phase2"]["dpo_score_files"] = len(list((P2 / "dpo" / "scores").glob("*.json")))
    inv["phase2"]["dpo_models"] = {m.name: sorted(x.name for x in m.iterdir()) for m in (P2 / "dpo" / "models").iterdir() if m.is_dir()}
    inv["phase2"]["explainer_runs"] = {r.name: sorted(x.name for x in r.iterdir()) for r in (P2 / "explainer" / "runs").iterdir() if r.is_dir()}
    inv["manifests"] = len(list((DATA / "manifests").glob("*.json")))
    inv["code_snapshots"] = len(list((DATA / "code_snapshots").glob("*")))
    (OUT / "inventory.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps(inv, indent=1)[:4000], flush=True)


def feats(r):
    return [r["rank_in_step"], r["step"], float(r["step_tool"] == "google_search"), r["n_sources_in_step"],
            np.log1p(r["source_len_words"]), r["sim_question"]]


def explainer_oof(model="Qwen3-4B-Base"):
    EXP = P2 / "explainer"
    rows = [json.loads(l) for l in open(EXP / "sites.jsonl")]
    preds = {}
    for k in range(5):
        for l in open(EXP / "runs" / f"{model}__fold_{k}" / "preds.jsonl"):
            x = json.loads(l); preds[(x["query_id"], x["site_id"])] = x
    X = np.array([feats(r) for r in rows]); fold = np.array([r["fold"] for r in rows])
    lr_inf, lr_t2 = np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(X[tr])
        lr_inf[te] = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), [rows[i]["influential"] for i in np.where(tr)[0]]).predict_proba(sc.transform(X[te]))[:, 1]
        lr_t2[te] = Ridge(1.0).fit(sc.transform(X[tr]), [rows[i]["T2"] for i in np.where(tr)[0]]).predict(sc.transform(X[te]))
    out = []
    for i, r in enumerate(rows):
        p = preds[(r["query_id"], r["site_id"])]
        out.append(dict(site_id=r["site_id"], query_id=r["query_id"], domain=r["domain"], split=r["split"], fold=r["fold"],
                        survey_flag=int(r["survey_flag"]), cited_in_base=int(r["cited_in_base"]), step_tool=r["step_tool"],
                        rank_in_step=r["rank_in_step"], step=r["step"], n_sources_in_step=r["n_sources_in_step"],
                        source_len_words=r["source_len_words"], sim_question=r["sim_question"],
                        influential=int(r["influential"]), T1=r["T1"], T2=r["T2"],
                        ex_inf=p["pred_inf"], ex_t1=p["pred_T1"], ex_t2=p["pred_T2"], lr_inf=lr_inf[i], lr_t2=lr_t2[i]))
    write_csv(OUT / "explainer_oof.csv", out)


def dpo_tables():
    D = P2 / "dpo"
    cands, srcs = [], []
    for l in open(D / "scores.jsonl"):
        r = json.loads(l)
        cands.append(dict(state_id=r["state_id"], cand=r["cand"], kind=r.get("kind"), tool_name=r.get("tool_name"),
                          n_sources=len(r.get("sources") or []), n_eligible=r.get("n_eligible"),
                          V_pred_T1=r.get("V_pred_T1"), V_pred_T2=r.get("V_pred_T2"), V_similarity=r.get("V_similarity"),
                          response_chars=len(r.get("response") or "")))
        for d in r.get("sources") or []:
            srcs.append(dict(state_id=r["state_id"], cand=r["cand"], tool_name=r.get("tool_name"), new=int(d["new"]),
                             survey_flag=int(d["survey_flag"]), eligible=int(d["eligible"]), sim=d["sim"],
                             pred_T1=d.get("pred_T1"), pred_T2=d.get("pred_T2"), pred_inf=d.get("pred_inf")))
    write_csv(OUT / "dpo_candidates.csv", cands)
    write_csv(OUT / "dpo_sources.csv", srcs)
    pairs = []
    for name in ("pred_T2", "similarity", "random", "pred_T1"):
        p = D / f"pairs_{name}.jsonl"
        if not p.exists():
            continue
        for l in open(p):
            x = json.loads(l)
            pairs.append(dict(set=name, state_id=x["state_id"], tool_name=x["tool_name"], gap=x.get("gap"),
                              V_chosen=x.get("V_chosen"), V_rejected=x.get("V_rejected"),
                              n_elig_chosen=x.get("n_elig_chosen"), n_elig_rejected=x.get("n_elig_rejected"),
                              cand_chosen=x["cand_chosen"], cand_rejected=x["cand_rejected"],
                              chosen_chars=len(x["chosen"]), rejected_chars=len(x["rejected"])))
    write_csv(OUT / "dpo_pairs.csv", pairs)


def eval_table():
    from eval_compare import GMETRICS, behaviour, grounding, rubric
    qs = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA / "phase2" / "queries_test_mini.jsonl")}
    rows = []
    for s in ("dr_tulu_released", "dpo_pred_T2", "dpo_similarity", "dpo_random"):
        r, g, b = rubric(s), grounding(s), behaviour(s, list(qs))
        for q, meta in qs.items():
            row = dict(system=s, query_id=q, domain=meta.get("domain"), rubric=r.get(q))
            for m in GMETRICS:
                row[m] = (g.get(m) or {}).get(q)
            row.update(b.get(q, {}))
            rows.append(row)
    write_csv(OUT / "eval_per_question.csv", rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    explainer_oof()
    dpo_tables()
    eval_table()
    inventory()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
