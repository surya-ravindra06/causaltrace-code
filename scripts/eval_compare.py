"""test_mini comparison of systems vs released DR Tulu (phase 2). Train env, CPU.

Rubric coverage per question from DATA/phase2/eval/<system>/scores/rubric/ (judge_eval.py). Paired over questions
judged ok for both systems; paired bootstrap (5000) CI of the mean difference; per domain, with Business &
Economics (a domain the explainer never saw) reported separately and also excluded from an "explainer domains" row.
Optional grounding: DATA/phase2/eval/<system>/grounding.jsonl (grounding_eval.py: cite_support_rate,
grounded_sentence_rate) if present for both the system and the reference.
Also behaviour: tool calls (S2 / Serper / browse), answer words, distinct citations.

  python scripts/eval_compare.py --systems dpo_pred_T2,dpo_similarity [--ref dr_tulu_released]
Writes DATA/phase2/eval/compare__<systems>.{json,md}
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
EV = DATA / "phase2" / "eval"
TAG = "rubric_v1_gemini38flash"
BE = "Business & Economics"


def rubric(system):
    out = {}
    for p in (EV / system / "scores" / "rubric").glob(f"*__{TAG}.json"):
        d = json.loads(p.read_text())
        if d.get("status") == "ok" and d.get("coverage") is not None:
            out[d["query_id"]] = d["coverage"]
    return out


def behaviour(system, qids):
    out = {}
    for q in qids:
        ip = EV / system / "runs" / q / "index.json"
        if not ip.exists():
            continue
        e = json.loads(ip.read_text()).get("base")
        if not e or e["status"] != "ok":
            continue
        r = json.loads((EV / system / "runs" / q / e["file"]).read_text())
        st = r.get("steps") or []
        out[q] = dict(tool_calls=r["n_tool_calls_total"], s2=sum(s["kind"] == "s2" for s in st),
                      serper=sum(s["kind"] == "serper" for s in st), browse=sum(s["kind"] == "browse" for s in st),
                      words=r["answer_word_count"],
                      citations=len(set(re.findall(r'<cite id="([^"]+)"', r["final_answer_text"] or ""))))
    return out


GMETRICS = ("cite_support_rate", "grounded_sentence_rate")


def grounding(system):
    """{metric: {query_id: value}} from grounding_eval.py output (empty if not run yet)."""
    p = EV / system / "grounding.jsonl"
    if not p.exists():
        return {}
    out = {m: {} for m in GMETRICS}
    for l in open(p):
        d = json.loads(l)
        for m in GMETRICS:
            if d.get(m) is not None:
                out[m][d["query_id"]] = d[m]
    return out


def paired(a, b, qids, rng, B=5000):
    q = [x for x in qids if x in a and x in b]
    if len(q) < 5:
        return None
    d = np.array([b[x] - a[x] for x in q])
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return dict(ref=round(float(np.mean([a[x] for x in q])), 4), sys=round(float(np.mean([b[x] for x in q])), 4),
                diff=round(float(d.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                hi=round(float(np.percentile(bs, 97.5)), 4), p_boot_le0=round(float((bs <= 0).mean()), 4), n=len(q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True)
    ap.add_argument("--ref", default="dr_tulu_released")
    ap.add_argument("--no-behaviour", action="store_true")
    a = ap.parse_args()
    qs = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA / "phase2" / "queries_test_mini.jsonl")}
    dom = {q: v["domain"] for q, v in qs.items()}
    rng = np.random.default_rng(20261205)
    ref_r, ref_g = rubric(a.ref), grounding(a.ref)
    ref_b = {} if a.no_behaviour else behaviour(a.ref, list(qs))
    res = {"ref": a.ref, "n_ref_judged": len(ref_r), "systems": {}}
    for sysname in a.systems.split(","):
        r, g = rubric(sysname), grounding(sysname)
        sub = {"all": list(qs), "explainer domains (no B&E)": [q for q in qs if dom[q] != BE]}
        for d in sorted(set(dom.values())):
            sub[f"domain: {d}"] = [q for q in qs if dom[q] == d]
        s = {"n_judged": len(r), "rubric": {k: paired(ref_r, r, v, rng) for k, v in sub.items()}}
        if g and ref_g:
            for m in GMETRICS:
                s[m] = {k: paired(ref_g[m], g[m], v, rng) for k, v in sub.items()
                        if k in ("all", "explainer domains (no B&E)")}
        if not a.no_behaviour:
            b = behaviour(sysname, list(qs))
            s["behaviour"] = {}
            for k in ("tool_calls", "s2", "serper", "browse", "words", "citations"):
                s["behaviour"][k] = paired({q: v[k] for q, v in ref_b.items()}, {q: v[k] for q, v in b.items()},
                                           list(qs), rng)
        res["systems"][sysname] = s
    tag = a.systems.replace(",", "+") + ("" if a.ref == "dr_tulu_released" else f"__vs_{a.ref}")
    (EV / f"compare__{tag}.json").write_text(json.dumps(res, indent=1))
    md = [f"# test_mini: systems vs {a.ref}", ""]
    for sysname, s in res["systems"].items():
        md += [f"## {sysname} (judged {s['n_judged']}; ref judged {res['n_ref_judged']})", "",
               "| metric | subset | ref | system | diff | 95% CI | n |", "|---|---|---|---|---|---|---|"]
        for metric in ("rubric",) + GMETRICS + ("behaviour",):
            for k, v in (s.get(metric) or {}).items():
                if v:
                    name = metric if metric != "behaviour" else k
                    subset = k if metric != "behaviour" else "all"
                    md.append(f"| {name} | {subset} | {v['ref']} | {v['sys']} | {v['diff']:+.4f} | [{v['lo']:+.4f}, "
                              f"{v['hi']:+.4f}] | {v['n']} |")
        md.append("")
    (EV / f"compare__{tag}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
