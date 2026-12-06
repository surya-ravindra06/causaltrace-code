"""Recompute every headline number of the project from the released files in results/ (no GPU, no API, no raw data).

    python scripts/summarize_results.py            # prints and writes results/SUMMARY.md

Needs numpy, pandas, pyarrow. Every number in README.md's result tables comes from here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LABELS = RES / "phase1" / "labels" / json.loads((RES / "phase1" / "labels" / "LATEST_all.json").read_text())["file"]
CHANCE_OR = 1 - 0.95 ** 2  # nominal false-positive rate of "p_T1 < .05 OR p_T2 < .05" (independent tests)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def r(x, nd):
    """round half up on the stored (already rounded) values, e.g. 0.2375 -> 0.238"""
    return round(x + (1e-9 if x >= 0 else -1e-9), nd)


def ci(d, k="est", nd=3):
    return f"{r(d[k], nd):+.{nd}f} [{r(d['lo'], nd):+.{nd}f}, {r(d['hi'], nd):+.{nd}f}]"


def phase1(out):
    d = pd.read_parquet(LABELS)
    d = d[d.site_valid]
    out += ["## Phase 1: source deletion (DR Tulu-8B, ResearchQA)", "",
            f"Labels: `{LABELS.relative_to(ROOT)}`: {len(d)} sites from {d.query_id.nunique()} questions, "
            f"K = {int(d.label_max_k.iloc[0])} keep vs {int(d.label_max_k.iloc[0])} delete continuations per site.", "",
            "| Metric | Mean | SD | Sites with p < 0.05 |", "|---|---|---|---|"]
    names = {"T1": "T1 rubric change (quality)", "T2": "T2 claim drift beyond noise (content)", "T4": "T4 next-query shift",
             "T5": "T5 retrieval divergence", "T7": "T7 change in tool calls"}
    for m, lab in names.items():
        out.append(f"| {lab} | {d[m].mean():+.3f} | {d[m].std():.3f} | {pct((d[f'p_{m}'] < .05).mean())} |")
    out.append(f"| **Influential** (p_T1 < .05 or p_T2 < .05) | | | **{pct(d.influential.mean())}** (nominal chance {pct(CHANCE_OR, 2)}) |")
    out += ["", f"Natural claim drift between two keep runs (T2 noise floor): mean {d.T2_noise_floor.mean():.3f}; "
            f"keep-vs-delete drift: {d.T2_cross_mean.mean():.3f}.", "", "| Group | Sites | Influential |", "|---|---|---|"]
    groups = [("cited in base answer", d.cited_in_base), ("not cited", ~d.cited_in_base),
              ("S2 paper snippet", d.step_tool == "snippet_search"), ("Google web result", d.step_tool == "google_search"),
              ("retrieval rank 1-2", d.rank_in_step <= 2), ("retrieval rank >= 6", d.rank_in_step >= 6)]
    groups += [(f"step: {s}", d.step_position == s) for s in ("early", "middle", "late")]
    for lab, m in groups:
        out.append(f"| {lab} | {int(m.sum())} | {pct(d[m].influential.mean())} |")
    t2s = d[d.p_T2 < .05]
    out += ["", f"Among T2-significant sites (n = {len(t2s)}), T1 > 0 (deletion hurt quality) in {pct((t2s.T1 > 0).mean())}.", ""]


def explainer(out):
    e = json.loads((RES / "phase2" / "explainer" / "eval__Qwen3-4B-Base.json").read_text())
    x = json.loads((RES / "phase2" / "explainer" / "extra__Qwen3-4B-Base.json").read_text())
    a = e["results"]["all (CV)"]
    out += ["## Phase 2a: influence explainer (Qwen3-4B-Base + LoRA; 5-fold CV grouped by source survey)", "",
            "| Target (metric) | Explainer | Similarity | Rank | Features | Cited (ref.) | Explainer − similarity |",
            "|---|---|---|---|---|---|---|"]
    for t, lab, fk in (("influential", "Influential (AUROC)", "features_logreg"), ("T2", "T2 content (Spearman)", "features_ridge"),
                       ("T1", "T1 quality (Spearman)", "features_ridge")):
        r = a[t]
        out.append(f"| {lab} | {r['explainer']['est']:.3f} [{r['explainer']['lo']:.3f}, {r['explainer']['hi']:.3f}] | "
                   f"{r['similarity']['est']:.3f} | {r['neg_rank']['est']:.3f} | {r[fk]['est']:.3f} | "
                   f"{r['cited_in_base (reference)']['est']:.3f} | {ci(r['explainer - similarity'])} |")
    ts = e["results"]["test split (train-split model)"]
    nf = e["results"]["no survey-flagged (CV)"]
    inc = x["incremental"]
    out += ["", f"- Original test split (60 unseen questions): AUROC {ts['influential']['explainer']['est']:.3f} vs "
            f"{ts['influential']['similarity']['est']:.3f} (similarity).",
            f"- Without survey-flagged sources: AUROC {nf['influential']['explainer']['est']:.3f} vs {nf['influential']['similarity']['est']:.3f}.",
            f"- Stacking explainer on simple features: ΔAUROC {ci(inc['influential AUROC (features+explainer) - features'])}.",
            f"- Gate decision: `{json.dumps(e['gate'])[:200]}`", ""]
    o = pd.read_csv(RES / "phase2" / "figdata" / "explainer_oof.csv")
    q = pd.qcut(o.ex_inf.rank(method="first"), 5, labels=False)
    out += [f"- Influential rate by explainer quintile (low → high): "
            + ", ".join(pct(o.influential[q == i].mean()) for i in range(5)), ""]


def dpo(out):
    out += ["## Phase 2b: step-level DPO (pair accuracy; 80 held-out validation pairs per reward, ±0.11 noise)", "",
            "| Reward | Train acc, epoch 2 (mean / max per batch) | Final validation acc |", "|---|---|---|"]
    for s in ("pred_T2", "similarity", "random"):
        rows = [json.loads(l) for l in open(RES / "phase2" / "dpo" / f"train_log__{s}.jsonl")]
        n = rows[-1]["of"]
        e2 = [x["acc"] for x in rows if "acc" in x and x["step"] > n / 2]
        last = [x for x in rows if "val_acc" in x][-1]
        out.append(f"| {s} | {np.mean(e2):.2f} / {max(e2):.2f} | {last['val_acc']:.2f} |")
    out.append("")


def oracle(out):
    o = json.loads((RES / "phase2" / "oracle" / "analysis.json").read_text())
    out += [f"## Phase 2c: oracle rollouts ({o['n_states']} clean states, {o['n_items']} candidate actions, "
            f"{o['n_runs_rubric']} judged continuations)", "",
            "Mean within-state Spearman between a decision-time score and the outcome (state-clustered bootstrap 95% CI).", "",
            "| Score | Final rubric | Share of the action's sources cited |", "|---|---|---|"]
    for k, lab in (("V_pred_T2", "explainer, predicted T2 (DPO reward)"), ("V_pred_T1", "explainer, predicted T1"),
                   ("V_similarity", "query similarity"), ("V_features", "simple-feature model"), ("V_random", "random")):
        out.append(f"| {lab} | {ci(o['results']['rubric'][k + ' spearman'])} | {ci(o['results']['cite'][k + ' spearman'])} |")
    out += ["", f"- Rubric vs cited share (descriptive): {o['results']['rubric']['cite spearman']['est']:+.3f}; "
            f"rubric vs answer words: {o['results']['rubric']['words spearman']['est']:+.3f}.",
            f"- Outcome reliability: within-state split-half r = {o['rubric_split_half_within_state_r']:.2f}.", ""]


def test_mini(out):
    t = json.loads((RES / "phase2" / "eval" / "compare__dpo_pred_T2+dpo_similarity+dpo_random.json").read_text())
    v = json.loads((RES / "phase2" / "eval" / "compare__dpo_pred_T2+dpo_similarity__vs_dpo_random.json").read_text())
    s = t["systems"]
    ref = s["dpo_pred_T2"]["rubric"]["all"]["ref"]
    out += [f"## Phase 2d: ResearchQA test_mini ({s['dpo_pred_T2']['rubric']['all']['n']} unseen questions, paired bootstrap)", "",
            "| System | Rubric | Δ vs released [95% CI] | Δ vs random pairs | Cited statements supported | Google searches / q | Words |",
            "|---|---|---|---|---|---|---|"]
    b0 = s["dpo_pred_T2"]["behaviour"]
    g0 = s["dpo_pred_T2"]["cite_support_rate"]["all"]["ref"]
    out.append(f"| released DR Tulu-8B | {ref:.4f} | – | – | {g0:.3f} | {b0['serper']['ref']:.2f} | {b0['words']['ref']:,.0f} |")
    for k, lab in (("dpo_random", "DPO, random pairs (control)"), ("dpo_similarity", "DPO, similarity reward"),
                   ("dpo_pred_T2", "DPO, explainer reward")):
        r = s[k]["rubric"]["all"]
        vr = "–" if k == "dpo_random" else ci(dict(est=v["systems"][k]["rubric"]["all"]["diff"], lo=v["systems"][k]["rubric"]["all"]["lo"],
                                                    hi=v["systems"][k]["rubric"]["all"]["hi"]), nd=4)
        out.append(f"| {lab} | {r['sys']:.4f} | {ci(dict(est=r['diff'], lo=r['lo'], hi=r['hi']), nd=4)} | {vr} | "
                   f"{s[k]['cite_support_rate']['all']['sys']:.3f} | {s[k]['behaviour']['serper']['sys']:.2f} | "
                   f"{s[k]['behaviour']['words']['sys']:,.0f} |")
    out.append("")


def main():
    out = ["# CausalTrace: all headline numbers", "",
           "Generated by `scripts/summarize_results.py` from the files in `results/`. Do not edit by hand.", ""]
    for f in (phase1, explainer, dpo, oracle, test_mini):
        f(out)
    text = "\n".join(out)
    (RES / "SUMMARY.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
