"""Pilot report (spec section 8): sham calibration, signal check, blocking check, % influential, cost sheet.

  python scripts/pilot_report.py [--labels <parquet>]   -> DATA/reports/pilot_report__<ts>.{md,json}
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.data import load_queries  # noqa: E402
from causaltrace.edits import matches  # noqa: E402
from causaltrace.generate import QueryState  # noqa: E402
from causaltrace.io_utils import atomic_write_text, now_iso, read_json, read_jsonl  # noqa: E402


def ts(s):
    return datetime.fromisoformat(s)


def main(a):
    import pandas as pd
    qs = [q for q in load_queries() if q["pilot"]]
    R = {"created": now_iso(), "n_queries": len(qs)}
    # ---------------- generation records
    status = Counter()
    by_arm = defaultdict(list)
    steps_total = steps_miss = 0
    miss_by_arm = Counter(); steps_by_arm = Counter()
    blocking_viol, blocked_events = [], 0
    t_first, t_last = None, None
    attempts_total = 0
    skips = {}
    for q in qs:
        d = C.DATA / "runs" / q["query_id"]
        if not (d / "index.json").exists():
            skips[q["query_id"]] = "not generated"
            continue
        st = QueryState(q["query_id"])
        qs_ = read_json(d / "query_status.json", {})
        if qs_.get("skip"):
            skips[q["query_id"]] = qs_["skip"]
        sites = {s["site_id"]: s for s in read_jsonl(d / "sites.jsonl")}
        for p in sorted((d / "attempts").glob("*.json")):
            r = read_json(p)
            attempts_total += 1
            for k in ("started", "finished"):
                t = ts(r[k])
                t_first = t if t_first is None or t < t_first else t_first
                t_last = t if t_last is None or t > t_last else t_last
        for rid, e in st.index.items():
            r = st.final_record(rid)
            arm = e["arm"]
            status[(arm, r["status"])] += 1
            by_arm[arm].append(r)
            for s in r["steps"]:
                steps_by_arm[arm] += 1
                if s.get("cache_hit") is False:
                    miss_by_arm[arm] += 1
            if arm == "delete":
                site = sites[e["site_id"]]
                blocked_events += len(r.get("blocking_log") or [])
                for s in r["steps"]:
                    for src in s.get("sources") or []:
                        if matches(src, site):
                            blocking_viol.append((rid, s["step"]))
    R["skipped_queries"] = skips
    R["final_status_by_arm"] = {f"{a}:{s}": n for (a, s), n in sorted(status.items())}
    R["attempts_total"] = attempts_total
    R["cache_miss_rate_by_arm"] = {a: (miss_by_arm[a] / steps_by_arm[a] if steps_by_arm[a] else None) for a in steps_by_arm}
    all_steps = sum(steps_by_arm.values())
    R["cache_miss_rate_overall"] = sum(miss_by_arm.values()) / all_steps if all_steps else None
    R["blocking_check"] = {"violations": blocking_viol, "n_block_events": blocked_events,
                           "pass": len(blocking_viol) == 0}
    wall = (t_last - t_first).total_seconds() / 3600 if t_first else None
    R["generation_wall_hours"] = wall
    R["gpu_hours"] = wall * 2 if wall else None  # 2 x A6000 held for the whole batch
    per = {}
    for arm, rs in by_arm.items():
        ok = [r for r in rs if r["status"] == "ok"]
        per[arm] = {"n": len(rs), "n_ok": len(ok),
                    "mean_wall_s": sum(r["wall_seconds"] for r in rs) / len(rs),
                    "mean_tokens_out": sum(r["tokens_out"] for r in rs) / len(rs),
                    "mean_tool_calls_after_prefix": sum(r["n_tool_calls_after_prefix"] for r in rs) / len(rs),
                    "mean_answer_words": (sum(r["answer_word_count"] for r in ok) / len(ok)) if ok else None,
                    "fallback_rate": sum(r["used_answer_fallback"] for r in rs) / len(rs)}
    R["per_arm"] = per
    # live tool calls (cost drivers)
    live = Counter()
    for f in (C.TOOL_CACHE).rglob("*.json"):
        live[f.parent.parent.name] += 1
    R["tool_cache_entries"] = dict(live)  # == number of paid/live calls that succeeded
    # ---------------- judge usage
    jt = Counter()
    for sub in ("rubric", "claims"):
        for f in (C.DATA / "scores" / sub).glob("*.json"):
            r = read_json(f)
            for c in r.get("calls", []):
                u = c.get("usage") or {}
                jt[f"{sub}_calls"] += 1
                jt[f"{sub}_prompt_tokens"] += u.get("prompt_tokens") or 0
                jt[f"{sub}_completion_tokens"] += u.get("completion_tokens") or 0
                jt[f"{sub}_thoughts_tokens"] += u.get("thoughts_tokens") or 0
    R["judge_usage"] = dict(jt)
    # ---------------- labels
    lab = a.labels
    if not lab:
        lp = read_json(C.DATA / "labels/LATEST_pilot.json")
        lab = str(C.DATA / "labels" / lp["file"]) if lp else None
    if lab:
        df = pd.read_parquet(lab)
        v = df[df["site_valid"]]
        R["labels_file"] = lab
        R["n_sites"], R["n_valid_sites"] = len(df), len(v)
        R["pct_influential_delete"] = float(v["influential"].mean()) if len(v) else None
        if "sham_influential" in v:
            R["sham_calibration"] = {"pct_significant": float(v["sham_influential"].mean()), "target": "<= 0.10",
                                     "pass": bool(v["sham_influential"].mean() <= 0.10)}
        cited = v[v["cited_in_base"]]
        R["signal_check_cited"] = {"n": len(cited), "pct_influential": float(cited["influential"].mean()) if len(cited) else None,
                                   "target": ">= 0.30"}
        R["by_selection_reason"] = v.groupby("selection_reason")["influential"].mean().to_dict()
        R["metric_means"] = {m: float(v[m].mean()) for m in ("T1", "T2", "T4", "T5", "T7") if m in v}
    out = C.DATA / "reports" / f"pilot_report__{now_iso()[:19].replace(':', '')}"
    atomic_write_text(out.with_suffix(".json"), json.dumps(R, indent=1, default=str), overwrite=False)
    md = ["# Pilot report", "", f"created {R['created']}", ""] + [f"- **{k}**: `{json.dumps(v, default=str)}`" for k, v in R.items()]
    atomic_write_text(out.with_suffix(".md"), "\n".join(md), overwrite=False)
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None)
    main(ap.parse_args())
