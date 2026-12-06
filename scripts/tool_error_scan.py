"""Scan run records for tool calls whose output is an error (e.g. Serper 'Not enough credits'). Train env, CPU.

  python scripts/tool_error_scan.py <runs_dir relative to DATA>   e.g. phase2/oracle/runs
Writes DATA/<runs_dir>/../tool_errors.json: per run_id {n_serper, n_serper_err, n_s2, n_s2_err, finished, err_first}.
"""
import glob
import json
import os
import sys
from pathlib import Path

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
PAT = ("Not enough credits", "MCP call failed", "API request failed")


def is_err(s):
    t = (s.get("tool_output_text") or "") + json.dumps(s.get("errors") or [])
    return bool(s.get("errors")) or any(p in t for p in PAT)


def main():
    rd = DATA / sys.argv[1]
    out = {}
    for ip in glob.glob(str(rd / "*" / "index.json")):
        d = os.path.dirname(ip)
        for rid, e in json.load(open(ip)).items():
            if e["status"] != "ok":
                continue
            r = json.load(open(os.path.join(d, e["file"])))
            st = [s for s in (r.get("steps") or []) if s.get("step", 0) > (r.get("prefix_tool_calls") or 0)]
            se = [s for s in st if s["kind"] == "serper"]; s2 = [s for s in st if s["kind"] == "s2"]
            errs = [s for s in st if is_err(s)]
            out[f"{r['query_id']}/{rid}"] = dict(n_serper=len(se), n_serper_err=sum(map(is_err, se)), n_s2=len(s2),
                                                n_s2_err=sum(map(is_err, s2)), n_err=len(errs),
                                                started=r.get("started"), finished=r.get("finished"),
                                                err_first=min((s["timestamp_start"] for s in errs), default=None))
    (rd.parent / "tool_errors.json").write_text(json.dumps(out, indent=0))
    n = len(out); bad = [k for k, v in out.items() if v["n_err"]]
    print(f"runs ok {n}; with any tool error after prefix {len(bad)}; serper-err runs "
          f"{sum(1 for v in out.values() if v['n_serper_err'])}; s2-err runs {sum(1 for v in out.values() if v['n_s2_err'])}")
    fs = sorted(v["started"] for v in out.values() if v["n_serper_err"] and v["started"])
    print("first started with serper err:", fs[:3])
    clean_after = sorted(v["started"] for v in out.values() if v["n_serper"] and not v["n_serper_err"] and v["started"])
    print("last started with clean serper:", clean_after[-3:])


if __name__ == "__main__":
    main()
