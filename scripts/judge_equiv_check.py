"""Batch-vs-online judge equivalence check on pilot runs (2026-12-01).

The same sampled pilot runs are judged three ways (same model + request content):
  ref    = the pilot's own scores (Vertex AI online)              tags rubric_v1_gemini38flash / claims_v1_gemini38flash
  online = Gemini API online, re-judged now  (noise baseline)     tags *_onlinechk
  batch  = Gemini API Batch Mode                                  tags *_batchchk
Batch is acceptable if batch-vs-ref differences look like online-vs-ref differences (the judge is not deterministic
even at temperature 0, so ref is not exactly reproducible by any transport).
  python scripts/judge_equiv_check.py --sample 50 --seed 0
"""
import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.io_utils import atomic_write_json, now_iso  # noqa: E402

BASE = {"rubric": "rubric_v1_gemini38flash", "claims": "claims_v1_gemini38flash"}


def load(kind, run_id, suffix):
    p = C.DATA / f"scores/{kind}" / f"{run_id}__{BASE[kind]}{suffix}.json"
    return json.loads(p.read_text()) if p.exists() else None


def compare(a, b):
    """a, b: (rubric, claims) records for one run -> per-run differences."""
    ra, ca = a
    rb, cb = b
    out = {}
    if ra and rb and ra.get("coverage") is not None and rb.get("coverage") is not None:
        out["cov_absdiff"] = abs(ra["coverage"] - rb["coverage"])
        la = {x["rubric"]: x["label"] for x in ra["per_item"]}
        lb = {x["rubric"]: x["label"] for x in rb["per_item"]}
        common = [k for k in la if k in lb]
        out["item_agree"] = sum(la[k] == lb[k] for k in common) / len(common) if common else None
        out["item_within1"] = (sum(abs(C_LAB[la[k]] - C_LAB[lb[k]]) <= 1 for k in common) / len(common)
                               if common else None)
    if ca and cb and ca.get("claims") is not None and cb.get("claims") is not None:
        na, nb = len(ca["claims"]), len(cb["claims"])
        out["nclaims_reldiff"] = abs(na - nb) / max(na, nb, 1)
        sa = {c.lower().strip() for c in ca["claims"]}
        sb = {c.lower().strip() for c in cb["claims"]}
        out["claims_exact_jaccard"] = len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0
    return out


def summarize(rows):
    keys = sorted({k for r in rows for k in r})
    s = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            s[k] = {"n": len(v), "mean": st.mean(v), "median": st.median(v), "max": max(v)}
    return s


if __name__ == "__main__":
    from causaltrace.scoring.prompts import RUBRIC_LABELS as C_LAB  # noqa: N811
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-ids-file", required=True, help="json list of run_ids that were judged by both transports")
    a = ap.parse_args()
    run_ids = json.loads(Path(a.run_ids_file).read_text())
    per_run, b_vs_ref, o_vs_ref, b_vs_o = [], [], [], []
    stat_counts = {}
    for rid in run_ids:
        ref = (load("rubric", rid, ""), load("claims", rid, ""))
        onl = (load("rubric", rid, "_onlinechk"), load("claims", rid, "_onlinechk"))
        bat = (load("rubric", rid, "_batchchk"), load("claims", rid, "_batchchk"))
        for name, rec in (("ref", ref), ("online", onl), ("batch", bat)):
            for kind, r in zip(("rubric", "claims"), rec):
                key = f"{name}_{kind}_{r['status'] if r else 'missing'}"
                stat_counts[key] = stat_counts.get(key, 0) + 1
        x, y, z = compare(bat, ref), compare(onl, ref), compare(bat, onl)
        b_vs_ref.append(x)
        o_vs_ref.append(y)
        b_vs_o.append(z)
        per_run.append({"run_id": rid, "batch_vs_ref": x, "online_vs_ref": y, "batch_vs_online": z,
                        "coverage": {"ref": ref[0] and ref[0].get("coverage"), "online": onl[0] and onl[0].get("coverage"),
                                     "batch": bat[0] and bat[0].get("coverage")}})
    res = {"created": now_iso(), "n_runs": len(run_ids), "status_counts": stat_counts,
           "batch_vs_ref": summarize(b_vs_ref), "online_vs_ref": summarize(o_vs_ref),
           "batch_vs_online": summarize(b_vs_o), "per_run": per_run}
    out = C.DATA / "reports" / f"judge_equiv__{now_iso()[:19].replace(':', '')}.json"
    atomic_write_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "per_run"}, indent=1))
    print("wrote", out)
