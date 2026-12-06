"""Completeness gate before scoring: every expected run (base, keep per edit step, delete/sham per site, k=1..K)
must have a final 'ok' index entry. Exit 0 = complete, 1 = incomplete. Writes DATA/reports/completeness__<ts>.json.
  CT_K=8 python scripts/check_pilot_complete.py [--scores]   (--scores: also require rubric + claims score files)
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C
from causaltrace.data import load_queries
from causaltrace.io_utils import now_iso, read_json, read_jsonl, write_new_json

from causaltrace.scoring.llm_stage import claims_path, rubric_path

SCORES = "--scores" in sys.argv
K = C.RUNS["k_keep"]
rep = {"K": K, "check_scores": SCORES, "no_scores": [], "created": now_iso(), "queries": {}, "missing": [], "not_ok": []}
for q in [q for q in load_queries() if q["pilot"]]:
    d = C.DATA / "runs" / q["query_id"]
    idx = read_json(d / "index.json", {})
    sites = read_jsonl(d / "sites.jsonl") if (d / "sites.jsonl").exists() else []
    exp = ["base"]
    for t in sorted({s["step"] for s in sites}):
        exp += [f"t{t}__keep{k}" for k in range(1, K + 1)]
    for s in sites:
        exp += [f"{s['site_id']}__{arm}{k}" for arm in ("delete", "sham") for k in range(1, K + 1)]
    miss = [r for r in exp if r not in idx]
    bad = [(r, idx[r]["status"], idx[r].get("failure_reason")) for r in exp if r in idx and idx[r]["status"] != "ok"]
    rep["queries"][q["query_id"]] = {"n_sites": len(sites), "n_expected": len(exp), "n_ok": len(exp) - len(miss) - len(bad)}
    if SCORES:
        for r in exp:
            if r in idx and idx[r]["status"] == "ok":
                rid = f"{q['query_id']}__{r}"
                if not (rubric_path(rid).exists() and claims_path(rid).exists()):
                    rep["no_scores"].append(rid)
    rep["missing"] += [f"{q['query_id']}/{r}" for r in miss]
    rep["not_ok"] += [[q["query_id"], *b] for b in bad]
rep["complete"] = not rep["missing"] and not rep["not_ok"] and not rep["no_scores"]
p = C.DATA / "reports" / f"completeness__K{K}{'_scores' if SCORES else ''}__{now_iso()[:19].replace(':', '')}.json"
write_new_json(p, rep)
tot = sum(v["n_expected"] for v in rep["queries"].values()); ok = sum(v["n_ok"] for v in rep["queries"].values())
print(f"K={K}: {ok}/{tot} expected runs ok; missing={len(rep['missing'])} not_ok={len(rep['not_ok'])} no_scores={len(rep['no_scores'])} -> {p}")
sys.exit(0 if rep["complete"] else 1)
