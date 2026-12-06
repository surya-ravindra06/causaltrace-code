"""Candidate figures for the paper (local, matplotlib). Each figure is written as PNG (200 dpi) and PDF to
docs/figures/paper/, named <section>_<what>. A figure whose input is missing is skipped with a note.

Inputs (all small, copied from Babel):
  results/phase1/labels/*.parquet                    phase 1 site labels (full run K=6; pilot K=4/6/8 with sham)
  results/phase2/explainer/{eval,extra}__*.json      explainer metrics with CIs
  results/phase2/figdata/*.csv, items_scored.jsonl   per-site / per-candidate / per-question tables (export_figure_data.py)
  results/phase2/oracle/analysis.json, eval/compare__*.json, dpo/train_log__*.jsonl

  python3 scripts/paper_figures.py [name-substring ...]

Colours follow the entity in every figure: explainer / pred_T2 blue, similarity orange, random aqua, feature model
violet, released DR Tulu and references gray. Palette = the dataviz reference categorical slots.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FD = RES / "phase2" / "figdata"
import os  # noqa: E402
# CT_SLIDES=1: slide versions (no built-in headline; the slide title carries it), PDF only, in docs/figures/slides
SLIDES = bool(os.environ.get("CT_SLIDES"))
OUT = ROOT / "docs" / "figures" / ("slides" if SLIDES else "paper")
TEXT, TEXT2, GRID, AXIS, GRAY, LIGHT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a", "#d9d9d9"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                          "#008a17", "#6a4ce2", "#ec4647")
C = {"explainer": BLUE, "pred_T2": BLUE, "similarity": ORANGE, "random": AQUA, "features": VIOLET, "rank": YELLOW,
     "cited": GRAY, "released": GRAY, "pred_T1": MAGENTA}
plt.rcParams.update({"font.size": 8.5, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 9,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                     "pdf.fonttype": 42})
RNG = np.random.default_rng(20261205)
MADE, SKIPPED = [], []


def save(fig, name):
    if SLIDES:
        if fig._suptitle is not None:
            fig._suptitle.set_visible(False)
        axes = [a for a in fig.axes if a.get_visible() and a.axison]
        if len(axes) == 1:  # single-panel figure: its title is the headline
            axes[0].set_title("")
    for ext in (("pdf",) if SLIDES else ("png", "pdf")):
        fig.savefig(OUT / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)  # deterministic files
    plt.close(fig)
    MADE.append(name)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def dot_ci(ax, y, est, lo, hi, color, size=30, horizontal=True, label=None):
    if horizontal:
        ax.hlines(y, lo, hi, color=color, lw=2, zorder=2)
    else:
        ax.vlines(y, lo, hi, color=color, lw=2, zorder=2)
    xy = ([est], [y]) if horizontal else ([y], [est])
    ax.scatter(*xy, s=size, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label)


def cluster_boot(df, fn, cluster="query_id", B=1000):
    """Point estimate + 95% CI of fn(df) with a bootstrap over clusters (queries)."""
    groups = [g for _, g in df.groupby(cluster)]
    est = fn(df)
    vals = []
    for _ in range(B):
        idx = RNG.integers(0, len(groups), len(groups))
        vals.append(fn(pd.concat([groups[i] for i in idx])))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, lo, hi


def labels(scope="all", tag="pairs_v1_k6"):
    fs = [f for f in glob.glob(str(RES / "phase1" / "labels" / f"sites__{scope}__*__{tag}__*.parquet")) if "shard" not in f]
    return pd.read_parquet(sorted(fs)[-1]) if fs else None


def need(*paths):
    miss = [str(p) for p in paths if not Path(p).exists()]
    return miss


# =============================================================== phase 1: measurement

def p1_noise_vs_effect():
    d = labels()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    sig = d.p_T2 < 0.05
    ax.scatter(d.T2_noise_floor[~sig], d.T2_cross_mean[~sig], s=5, color=LIGHT, lw=0, label=f"not significant ({(~sig).sum():,})", zorder=2)
    ax.scatter(d.T2_noise_floor[sig], d.T2_cross_mean[sig], s=7, color=BLUE, lw=0, label=f"T2 significant ({sig.sum():,})", zorder=3)
    lo, hi = 0.45, 1.0
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=0.8, ls="--", zorder=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("drift between two KEEP continuations\n(natural variation, 1 − claim F1)")
    ax.set_ylabel("drift between KEEP and DELETE continuations")
    m0, m1 = d.T2_noise_floor.mean(), d.T2_cross_mean.mean()
    ax.text(0.47, 0.97, f"mean keep–keep {m0:.3f}\nmean keep–delete {m1:.3f}", va="top", fontsize=7.5, color=TEXT2)
    ax.legend(loc="lower right", fontsize=7, markerscale=2)
    ax.set_title("Deleting a source adds little drift\nbeyond the agent's own randomness")
    save(fig, "p1_noise_vs_effect")


def p1_sig_rates():
    d, pk6 = labels(), labels("pilot", "pairs_v1_k6")
    rows = [("T1  Δ rubric", (d.p_T1 < .05)), ("T2  claim drift", (d.p_T2 < .05)), ("T4  next query", (d.p_T4 < .05)),
            ("T5  retrieval", (d.p_T5 < .05)), ("T7  tool calls", (d.p_T7 < .05)), ("influential (T1 or T2)", d.influential.astype(bool))]
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for i, (lab, s) in enumerate(rows):
        dd = d.assign(v=s.astype(float))
        e, lo, hi = cluster_boot(dd, lambda x: x.v.mean(), B=500)
        col = BLUE if lab.startswith(("T2", "influential")) else GRAY
        ax.barh(-i, e * 100, color=col, height=0.62, zorder=2)
        ax.errorbar(e * 100, -i, xerr=[[100 * (e - lo)], [100 * (hi - e)]], color=TEXT, lw=0.8, capsize=2, zorder=3)
        ax.text(hi * 100 + 0.6, -i, f"{e * 100:.1f}%", va="center", fontsize=7.5)
        chance = 9.75 if lab.startswith("influential") else 5.0
        ax.vlines(chance, -i - 0.4, -i + 0.4, color=RED, lw=1.4, zorder=4)
    ax.vlines([], 0, 0, color=RED, lw=1.4, label="chance level (α = 0.05; 9.75% for the OR of two tests)")
    if pk6 is not None:
        sh = pk6.sham_influential.mean() * 100
        ax.scatter([sh], [-5], marker="D", s=22, color=TEXT, zorder=5, label=f"sham edit, pilot (K=6): {sh:.1f}%")
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"sites with p < 0.05 (%)  ·  {len(d):,} sites, K = 6 keep vs 6 delete")
    grid(ax, "x"); ax.set_xlim(0, 22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.28), fontsize=6.8, ncol=1)
    ax.set_title("Which metrics detect a deletion effect")
    save(fig, "p1_significance_rates")


def p1_pvalues():
    d = labels()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3), sharey=True)
    for ax, m, col in zip(axes, ["T1", "T2"], [GRAY, BLUE]):
        p = d[f"p_{m}"].dropna().values
        bins = np.linspace(0, 1, 21)
        ax.hist(p, bins=bins, color=col, edgecolor="white", lw=0.6, zorder=2)
        ax.axhline(len(p) / 20, color=RED, lw=1, ls="--", zorder=3)
        ax.set_title(f"{m}: p-values over {len(p):,} sites")
        if m == "T2":
            pi0 = min(1.0, np.mean(p > 0.5) / 0.5)  # Storey's estimator, lambda = 0.5
            note = f"Storey π₀ = {pi0:.2f}\n→ ≈{(1 - pi0) * 100:.0f}% of sources truly move T2"
        else:
            note = (f"{np.mean(p > 0.95) * 100:.0f}% of sites at p ≈ 1: tied rubric\nscores make the test conservative,\n"
                    f"so π₀ is not estimable; excess at\np < 0.05: {np.mean(p < 0.05) * 100:.1f}% vs 5%")
        ax.text(0.97, 0.95 if m == "T2" else 0.6, note, transform=ax.transAxes, ha="right", va="top", fontsize=7, color=TEXT)
        ax.set_xlabel("permutation p-value"); grid(ax)
    axes[0].set_ylabel("sites")
    axes[1].text(0.5, len(d) / 20 * 1.04, "uniform (no effect)", color=RED, fontsize=7, ha="center", va="bottom")
    fig.suptitle("Excess of small p-values = real but sparse effects", x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.04)
    save(fig, "p1_pvalue_histograms")


def p1_influence_by_group():
    d = labels().copy()
    d["v"] = d.influential.astype(float)
    groups = [("Cited in the base answer", "cited_in_base", [(True, "cited"), (False, "not cited")]),
              ("Pick type (site selection)", "selection_reason", [("cited", "cited pick"), ("random", "random pick"), ("uncited", "uncited pick")]),
              ("Tool that returned the source", "step_tool", [("snippet_search", "S2 paper snippet"), ("google_search", "Google web result")]),
              ("Position of the step", "step_position", [("early", "early"), ("middle", "middle"), ("late", "late")]),
              ("Domain", "domain", [(x, x) for x in sorted(d.domain.unique())])]
    ys, labs, y = [], [], 0
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    for title, col, vals in groups:
        ax.text(-0.5, y, title, fontsize=8, fontweight="bold", va="center", transform=ax.get_yaxis_transform())
        y -= 1
        for v, lab in vals:
            sub = d[d[col] == v]
            e, lo, hi = cluster_boot(sub, lambda x: x.v.mean(), B=500)
            dot_ci(ax, y, e * 100, lo * 100, hi * 100, BLUE, size=26)
            ax.text(hi * 100 + 0.8, y, f"{e * 100:.1f}%  (n={len(sub)})", va="center", fontsize=6.8, color=TEXT2)
            ys.append(y); labs.append(lab); y -= 1
        y -= 0.4
    ax.axvline(9.75, color=RED, lw=1, ls="--", zorder=1)
    ax.text(9.9, 0.3, "chance", color=RED, fontsize=7)
    ax.axvline(d.v.mean() * 100, color=TEXT2, lw=0.8, zorder=1)
    ax.text(d.v.mean() * 100 + 0.2, 0.3, f"all {d.v.mean() * 100:.1f}%", color=TEXT2, fontsize=7)
    ax.set_yticks(ys, labs); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 36); ax.set_ylim(y + 0.5, 1)
    ax.set_xlabel("influential sources (%)  ·  95% CI, bootstrap over queries")
    grid(ax, "x")
    ax.set_title("Where influential sources are")
    save(fig, "p1_influence_by_group")


def p1_rank():
    d = labels().copy(); d["v"] = d.influential.astype(float)
    d["r"] = d.rank_in_step.clip(upper=5)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    xs, es = [], []
    for r in range(6):
        sub = d[d.r == r]
        e, lo, hi = cluster_boot(sub, lambda x: x.v.mean(), B=500)
        dot_ci(ax, r, e * 100, lo * 100, hi * 100, BLUE, horizontal=False)
        ax.text(r, 1.2, f"n={len(sub)}", ha="center", fontsize=6.5, color=TEXT2)
        xs.append(r); es.append(e * 100)
    ax.plot(xs, es, color=BLUE, lw=1, alpha=0.5, zorder=1)
    ax.axhline(9.75, color=RED, lw=1, ls="--"); ax.text(5.4, 10.2, "chance", color=RED, fontsize=7, ha="right")
    ax.set_xticks(range(6), ["1", "2", "3", "4", "5", "6+"])
    ax.set_xlabel("retrieval rank of the source within its tool output"); ax.set_ylabel("influential (%)")
    ax.set_ylim(0, 32); grid(ax)
    ax.set_title("Top-ranked results matter more")
    save(fig, "p1_influence_by_rank")


def p1_t1_vs_t2():
    d = labels()
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    cat = np.where(d.p_T1 < .05, "T1", np.where(d.p_T2 < .05, "T2", "none"))
    for k, col, lab, s in [("none", LIGHT, "neither significant", 4), ("T2", BLUE, "T2 significant", 8), ("T1", ORANGE, "T1 significant", 10)]:
        m = cat == k
        ax.scatter(d.T2[m], d.T1[m], s=s, color=col, lw=0, label=f"{lab} ({m.sum()})", zorder=3 if k != "none" else 2)
    ax.axhline(0, color=TEXT2, lw=0.6); ax.axvline(0, color=TEXT2, lw=0.6)
    s2 = d[d.p_T2 < .05]
    ax.text(0.98, 0.04, f"among T2-significant sites,\nT1 > 0 in {np.mean(s2.T1 > 0) * 100:.0f}% (helpful ≈ harmful)",
            transform=ax.transAxes, ha="right", fontsize=7, color=TEXT2)
    ax.set_xlabel("T2: extra claim drift caused by the deletion"); ax.set_ylabel("T1: rubric(keep) − rubric(delete)")
    ax.legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=2); grid(ax, "both")
    ax.set_title("Content change vs quality change per source")
    save(fig, "p1_T1_vs_T2")


def p1_reliability():
    d = labels()
    par = lambda col: np.array([np.array(json.loads(v) if isinstance(v, str) else v, float)[:6] for v in d[col]])  # noqa: E731
    A, Bm = par("T1_per_run_A"), par("T1_per_run_B")
    h1 = A[:, :3].mean(1) - Bm[:, :3].mean(1)
    h2 = A[:, 3:].mean(1) - Bm[:, 3:].mean(1)
    r = pearsonr(h1, h2)[0]
    keep_sd = np.mean(A.std(1, ddof=1))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.45})
    ax = axes[0]
    ax.scatter(h1, h2, s=4, color=GRAY, lw=0, alpha=0.7)
    ax.axhline(0, color=TEXT2, lw=0.5); ax.axvline(0, color=TEXT2, lw=0.5)
    ax.set_xlabel("T1 from runs 1–3 of each arm"); ax.set_ylabel("T1 from runs 4–6")
    ax.set_title(f"T1 split-half r = {r:.2f}\n(Spearman–Brown, 6 runs: {2 * r / (1 + r):.2f})")
    ax.set_aspect("equal"); lim = 0.25; ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); grid(ax, "both")
    ax = axes[1]
    ax.hist(A.std(1, ddof=1), bins=30, color=GRAY, edgecolor="white", lw=0.5, label="SD of rubric over the 6 KEEP runs", zorder=2)
    ax.axvline(keep_sd, color=TEXT, lw=1)
    ax.text(keep_sd + 0.003, ax.get_ylim()[1] * 0.92, f"mean SD {keep_sd:.3f}\nvs |T1| mean {np.abs(d.T1).mean():.3f}", fontsize=7)
    ax.set_xlabel("rubric SD across the 6 KEEP runs of a site"); ax.set_ylabel("sites"); grid(ax)
    ax.set_title("Run-to-run rubric noise\n(same prefix, nothing removed)")
    save(fig, "p1_T1_reliability")


def p1_pilot_k():
    rows = []
    for tag, k in [("pairs_v1", 4), ("pairs_v1_k6", 6), ("pairs_v1_k8", 8)]:
        p = labels("pilot", tag)
        if p is None:
            continue
        cited = p[p.cited_in_base.astype(bool)]
        rows.append(dict(K=k, delete=p.influential.mean() * 100, sham=p.sham_influential.mean() * 100,
                         cited=cited.influential.mean() * 100))
    if not rows:
        SKIPPED.append("p1_pilot_K"); return
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.plot(r.K, r.delete, color=BLUE, marker="o", lw=2, label="delete (all pilot sites)")
    ax.plot(r.K, r.cited, color=BLUE, marker="s", lw=1.2, ls="--", label="delete, sources cited in the base answer")
    ax.plot(r.K, r.sham, color=GRAY, marker="D", lw=2, label="sham edit (nothing removed)")
    ax.axhline(9.75, color=RED, lw=1, ls=":"); ax.text(5.0, 8.0, "nominal false-positive rate", color=RED, fontsize=6.8)
    for _, x in r.iterrows():
        ax.text(x.K - 0.12, x.delete + 1.0, f"{x.delete:.0f}%", ha="right", fontsize=7, color=BLUE)
    ax.set_xticks([4, 6, 8]); ax.set_xlabel("continuations per arm (K)"); ax.set_ylabel("sites significant (%)")
    ax.set_ylim(0, 40); grid(ax); ax.legend(fontsize=6.8, loc="upper left")
    ax.set_title("Pilot (55 sites): power vs K;\nK = 6 chosen for the full run")
    save(fig, "p1_pilot_K")


# =============================================================== phase 2a: explainer

def ex_metrics():
    p = RES / "phase2" / "explainer" / "eval__Qwen3-4B-Base.json"
    r = json.loads(p.read_text())["results"]["all (CV)"]
    panels = [("influential", "AUROC, influential (yes/no)", 0.5, "features_logreg"), ("T2", "Spearman ρ, T2 (claim drift)", 0.0, "features_ridge"),
              ("T1", "Spearman ρ, T1 (Δ rubric)", 0.0, "features_ridge")]
    rows = [("explainer", "explainer (Qwen3-4B + LoRA)", C["explainer"]), (None, "feature model (rank, step, tool, …)", C["features"]),
            ("similarity", "query–source similarity", C["similarity"]), ("neg_rank", "retrieval rank", C["rank"]),
            ("cited_in_base (reference)", "cited in answer (not decision-time)", C["cited"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=True)
    for ax, (t, title, ref, fkey) in zip(axes, panels):
        for i, (k, lab, col) in enumerate(rows):
            v = r[t][k or fkey]
            dot_ci(ax, -i, v["est"], v["lo"], v["hi"], col, size=28)
        ax.axvline(ref, color=TEXT2, lw=0.8, zorder=1)
        ax.set_title(title, fontsize=8.5); grid(ax, "x")
    axes[0].set_yticks([-i for i in range(len(rows))], [x[1] for x in rows]); axes[0].tick_params(axis="y", length=0)
    fig.suptitle("Explainer vs decision-time baselines (5-fold CV grouped by survey, 2,079 sites; 95% CI over queries)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold", y=1.06)
    save(fig, "ex_metrics_vs_baselines")


def ex_domains():
    r = json.loads((RES / "phase2" / "explainer" / "eval__Qwen3-4B-Base.json").read_text())["results"]
    doms = [k for k in r if k.startswith("domain:")]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for i, dname in enumerate(doms):
        for j, (k, col) in enumerate([("explainer", C["explainer"]), ("features_logreg", C["features"]), ("similarity", C["similarity"])]):
            v = r[dname]["influential"][k]
            dot_ci(ax, -i + (j - 1) * 0.22, v["est"], v["lo"], v["hi"], col, size=18)
    ax.axvline(0.5, color=TEXT2, lw=0.8)
    ax.set_yticks([-i for i in range(len(doms))], [d.replace("domain: ", "").replace(" (CV)", "") + f"  (n={r[d]['influential']['explainer']['n']})" for d in doms])
    ax.tick_params(axis="y", length=0); grid(ax, "x")
    ax.set_xlabel("AUROC for influential (95% CI)")
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=l) for l, c in
                       [("explainer", C["explainer"]), ("feature model", C["features"]), ("similarity", C["similarity"])]],
              loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
    ax.set_title("Explainer AUROC per domain")
    save(fig, "ex_auroc_by_domain")


def ex_strata():
    x = json.loads((RES / "phase2" / "explainer" / "extra__Qwen3-4B-Base.json").read_text())["strata"]
    keys = [("cited in base", "cited in the answer"), ("not cited in base", "not cited"), ("tool snippet_search", "S2 snippet steps"),
            ("tool google_search", "Google steps")]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    for i, (k, lab) in enumerate(keys):
        for j, (m, col) in enumerate([("explainer", C["explainer"]), ("features_logreg", C["features"]), ("similarity", C["similarity"])]):
            v = x[k][m]
            dot_ci(ax, -i + (j - 1) * 0.22, v["est"], v["lo"], v["hi"], col, size=18)
    ax.axvline(0.5, color=TEXT2, lw=0.8)
    ax.set_yticks([-i for i in range(len(keys))], [f"{lab}\n(n={x[k]['explainer']['n']}, base rate {x[k]['base rate'] * 100:.0f}%)" for k, lab in keys])
    ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_xlabel("AUROC for influential (95% CI)")
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=l) for l, c in
                       [("explainer", C["explainer"]), ("feature model", C["features"]), ("similarity", C["similarity"])]],
              loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
    ax.set_title("The predictable signal lives in sources the agent uses")
    save(fig, "ex_auroc_by_stratum")


def _oof():
    p = FD / "explainer_oof.csv"
    return pd.read_csv(p) if p.exists() else None


def ex_roc():
    d = _oof()
    if d is None:
        SKIPPED.append("ex_roc (needs figdata)"); return
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, ax = plt.subplots(figsize=(3.3, 3.2))
    for col, lab, c, ls in [("ex_inf", "explainer", C["explainer"], "-"), ("lr_inf", "feature model", C["features"], "-"),
                            ("sim_question", "similarity", C["similarity"], "-"), ("neg_rank", "retrieval rank", C["rank"], "-"),
                            ("cited_in_base", "cited (reference)", C["cited"], "--")]:
        s = -d.rank_in_step if col == "neg_rank" else d[col]
        fpr, tpr, _ = roc_curve(d.influential, s)
        ax.plot(fpr, tpr, color=c, lw=1.8 if col == "ex_inf" else 1.2, ls=ls, label=f"{lab}  {roc_auc_score(d.influential, s):.3f}")
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.6, ls=":")
    ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate"); ax.set_aspect("equal")
    ax.legend(fontsize=6.8, loc="lower right", title="AUROC (out of fold)", title_fontsize=7); grid(ax, "both")
    ax.set_title("ROC for influential sources")
    save(fig, "ex_roc")


def ex_lift():
    d = _oof()
    if d is None:
        SKIPPED.append("ex_lift (needs figdata)"); return
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    q = 5
    for j, (col, lab, c) in enumerate([("ex_inf", "explainer", C["explainer"]), ("lr_inf", "feature model", C["features"]),
                                       ("sim_question", "similarity", C["similarity"])]):
        b = pd.qcut(d[col].rank(method="first"), q, labels=False)
        for k in range(q):
            sub = d[b == k].assign(v=lambda x: x.influential.astype(float))
            e, lo, hi = cluster_boot(sub, lambda x: x.v.mean(), B=300)
            dot_ci(ax, k + (j - 1) * 0.2, e * 100, lo * 100, hi * 100, c, horizontal=False, size=18, label=lab if k == 0 else None)
    ax.axhline(d.influential.mean() * 100, color=TEXT2, lw=0.8, ls="--"); ax.text(4.45, d.influential.mean() * 100 + 0.8, "base rate", fontsize=6.8, color=TEXT2, ha="right")
    ax.set_xticks(range(q), ["lowest", "2", "3", "4", "highest"]); ax.set_xlabel("score quintile (out of fold)")
    ax.set_ylabel("influential (%)"); grid(ax); ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Influence rate by predicted-score quintile")
    save(fig, "ex_lift_quintiles")


def ex_calibration():
    d = _oof()
    if d is None:
        SKIPPED.append("ex_calibration (needs figdata)"); return
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    b = pd.qcut(d.ex_inf.rank(method="first"), 10, labels=False)
    g = d.groupby(b).agg(p=("ex_inf", "mean"), y=("influential", "mean"), n=("influential", "size"))
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    ax.errorbar(g.p, g.y, yerr=1.96 * se, fmt="o", color=C["explainer"], ms=4, lw=1, capsize=2)
    m = max(g.p.max(), g.y.max()) * 1.1
    ax.plot([0, m], [0, m], color=TEXT2, lw=0.6, ls=":")
    ax.set_xlabel("mean predicted P(influential)"); ax.set_ylabel("observed influential rate"); grid(ax, "both")
    ax.set_title("Calibration (deciles, out of fold)")
    ax.text(0.97, 0.05, "class-weighted training inflates\nprobabilities; the ranking is used", transform=ax.transAxes,
            ha="right", fontsize=6.8, color=TEXT2)
    save(fig, "ex_calibration")


def ex_t2_binned():
    d = _oof()
    if d is None:
        SKIPPED.append("ex_t2_binned (needs figdata)"); return
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for j, (col, lab, c) in enumerate([("ex_t2", "explainer", C["explainer"]), ("lr_t2", "feature model", C["features"]),
                                       ("sim_question", "similarity", C["similarity"])]):
        b = pd.qcut(d[col].rank(method="first"), 10, labels=False)
        g = d.groupby(b).T2.agg(["mean", "sem"])
        ax.errorbar(np.arange(10) + (j - 1) * 0.18, g["mean"], yerr=1.96 * g["sem"], fmt="o-", color=c, ms=3, lw=1, capsize=1.5,
                    label=f"{lab} (ρ = {spearmanr(d[col], d.T2)[0]:.2f})")
    ax.axhline(0, color=TEXT2, lw=0.6)
    ax.set_xticks(range(10), [str(i + 1) for i in range(10)]); ax.set_xlabel("decile of the score (out of fold)")
    ax.set_ylabel("observed T2 (mean ± 95% CI)"); grid(ax); ax.legend(fontsize=6.8, loc="upper left")
    ax.set_title("Predicted vs measured claim drift")
    save(fig, "ex_T2_by_decile")


# =============================================================== phase 2b: DPO

def dpo_training():
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.3))
    for k in ("pred_T2", "similarity", "random"):
        p = RES / "phase2" / "dpo" / f"train_log__{k}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        tr = [r for r in rows if "loss" in r and "val_acc" not in r]
        va = [r for r in rows if "val_acc" in r and r.get("step", 0) > 0]
        if tr:
            keys = tr[0].keys()
            lk = "loss"; ak = next((x for x in ("acc", "train_acc", "reward_acc") if x in keys), None)
            mk = next((x for x in ("margin", "reward_margin", "margins") if x in keys), None)
            s = [r["step"] for r in tr]
            sm = lambda v: pd.Series(v).rolling(5, min_periods=1).mean()  # noqa: E731
            axes[0].plot(s, sm([r[lk] for r in tr]), color=C[k], lw=1.5, label=k)
            if ak:
                axes[1].plot(s, sm([r[ak] for r in tr]), color=C[k], lw=1.5, label=f"{k} train")
            if mk:
                axes[2].plot(s, sm([r[mk] for r in tr]), color=C[k], lw=1.5, label=k)
        if va:
            axes[1].plot([r["step"] for r in va], [r["val_acc"] for r in va], color=C[k], lw=1.2, ls="--", marker="o", ms=3)
    axes[0].set_title("DPO loss"); axes[1].set_title("pair accuracy")
    axes[1].text(0.98, 0.04, "solid: training pairs\ndashed: 80 held-out pairs", transform=axes[1].transAxes, ha="right",
                 fontsize=6.8, color=TEXT2); axes[2].set_title("reward margin")
    axes[1].axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    for ax in axes:
        ax.set_xlabel("optimizer step"); grid(ax)
    axes[0].legend(fontsize=7)
    fig.suptitle("Step-level DPO fits its training pairs but does not generalize to new states", x=0.01, ha="left",
                 fontsize=9.5, fontweight="bold", y=1.07)
    save(fig, "dpo_training_curves")


def dpo_count_confound():
    p = FD / "dpo_candidates.csv"
    if not p.exists():
        SKIPPED.append("dpo_count_confound (needs figdata)"); return
    d = pd.read_csv(p)
    d = d[(d.kind == "search") & d.n_eligible.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.35})
    for ax, (v, lab, c) in zip(axes, [("V_similarity", "similarity reward", C["similarity"]), ("V_pred_T2", "explainer reward (pred T2)", C["pred_T2"])]):
        g = d.groupby(d.n_eligible.clip(upper=10))[v].agg(["mean", "sem", "size"])
        ax.errorbar(g.index, g["mean"], yerr=1.96 * g["sem"], fmt="o-", color=c, ms=3.5, lw=1.2, capsize=1.5)
        r = spearmanr(d.n_eligible, d[v])[0]
        ax.set_title(f"{lab}\nρ(V, #sources) = {r:.2f}", fontsize=8.5)
        ax.set_xlabel("eligible (new, non-survey) sources returned"); ax.set_ylabel("action value V = Σ R(source)"); grid(ax)
    fig.suptitle("A summed reward mostly counts sources → pairs are count-matched", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", y=1.13)
    save(fig, "dpo_reward_vs_count")


def dpo_reward_agreement():
    p = FD / "dpo_sources.csv"
    if not p.exists():
        SKIPPED.append("dpo_reward_agreement (needs figdata)"); return
    d = pd.read_csv(p)
    d = d[d.eligible == 1].dropna(subset=["pred_T2"])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    hb = ax.hexbin(d.sim, d.pred_T2, gridsize=45, cmap="Blues", mincnt=1, bins="log", linewidths=0)
    ax.set_xlabel("query–source similarity"); ax.set_ylabel("explainer predicted T2")
    ax.set_title(f"Two source rewards, {len(d):,} sources\nSpearman ρ = {spearmanr(d.sim, d.pred_T2)[0]:.2f}")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8); cb.set_label("sources (log)", fontsize=7); cb.outline.set_visible(False)
    save(fig, "dpo_reward_agreement")


# =============================================================== phase 2c: oracle

def _items():
    p = FD / "items_scored.jsonl"
    if not p.exists():
        return None
    d = pd.DataFrame([json.loads(l) for l in open(p)])
    bad = set(d.loc[d.n_err > 0, "state_id"])  # same as oracle_analysis --subset clean_states
    return d[~d.state_id.isin(bad)]


def or_scores():
    p = RES / "phase2" / "oracle" / "analysis.json"
    d = json.loads(p.read_text())
    rows = [("V_pred_T2", "explainer pred T2 (DPO reward)", C["pred_T2"]), ("V_features", "feature model", C["features"]),
            ("V_similarity", "similarity", C["similarity"]), ("V_pred_T1", "explainer pred T1", C["pred_T1"]), ("V_random", "random", C["random"])]
    panels = [("rubric", "Final-answer rubric"), ("cite", "Share of the action's sources\ncited in the final answer")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for ax, (out, title) in zip(axes, panels):
        r = d["results"][out]
        for i, (k, _, c) in enumerate(rows):
            v = r[f"{k} spearman"]
            dot_ci(ax, -i, v["est"], v["lo"], v["hi"], c)
        ax.axvline(0, color=TEXT2, lw=0.8, zorder=1); ax.set_xlim(-0.2, 0.5); grid(ax, "x")
        ax.set_title(f"{title}  ({r['n_states']} states)", fontsize=8.5)
        ax.set_xlabel("within-state Spearman (95% CI)")
    axes[0].set_yticks([-i for i in range(len(rows))], [x[1] for x in rows]); axes[0].tick_params(axis="y", length=0)
    fig.suptitle("Oracle rollouts: scores predict what gets cited, not answer quality", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", y=1.08)
    save(fig, "or_score_vs_outcome")


def or_chain():
    d = _items()
    if d is None:
        SKIPPED.append("or_chain (needs figdata)"); return
    d = d.dropna(subset=["rubric", "cite"]).copy()
    for c in ["rubric", "cite", "V_pred_T2"]:
        d[c + "_c"] = d[c] - d.groupby("state_id")[c].transform("mean")
    d["V_rank"] = d.groupby("state_id").V_pred_T2.rank(pct=True)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.6), gridspec_kw={"wspace": 0.42})
    pairs = [("V_rank", "cite_c", "explainer score (rank within state)", "cited share (minus state mean)", C["pred_T2"]),
             ("cite_c", "rubric_c", "cited share (minus state mean)", "rubric (minus state mean)", GRAY),
             ("V_rank", "rubric_c", "explainer score (rank within state)", "rubric (minus state mean)", C["pred_T2"])]
    titles = ["(a) score → citation: yes", "(b) citation → quality: no", "(c) score → quality: no"]
    for ax, (x, y, xl, yl, c), t in zip(axes, pairs, titles):
        ax.scatter(d[x], d[y], s=4, color=c, alpha=0.35, lw=0)
        b = pd.qcut(d[x].rank(method="first"), 5, labels=False)
        g = d.groupby(b).agg(x=(x, "mean"), y=(y, "mean"), s=(y, "sem"))
        ax.errorbar(g.x, g.y, yerr=1.96 * g.s, fmt="o-", color=TEXT, ms=3.5, lw=1.2, capsize=2, zorder=4)
        ax.axhline(0, color=TEXT2, lw=0.6)
        ax.set_xlabel(xl, fontsize=7.5); ax.set_ylabel(yl, fontsize=7.5); ax.set_title(t, fontsize=8.5); grid(ax)
        lim = np.nanpercentile(np.abs(d[y]), 98); ax.set_ylim(-lim, lim)
    fig.suptitle(f"Where the reward chain breaks ({d.state_id.nunique()} states, {len(d)} candidate actions; black = quintile means)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.07)
    save(fig, "or_reward_chain")


def or_reliability():
    d = _items()
    if d is None:
        SKIPPED.append("or_reliability (needs figdata)"); return
    rr = d[d.rub_by_r.apply(lambda x: isinstance(x, dict) and len(x) >= 2)].copy()
    rr["r0"] = rr.rub_by_r.apply(lambda x: x[sorted(x)[0]]); rr["r1"] = rr.rub_by_r.apply(lambda x: x[sorted(x)[1]])
    for c in ("r0", "r1"):
        rr[c + "c"] = rr[c] - rr.groupby("state_id")[c].transform("mean")
    r = pearsonr(rr.r0c, rr.r1c)[0]
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.scatter(rr.r0c, rr.r1c, s=5, color=GRAY, alpha=0.6, lw=0)
    ax.axhline(0, color=TEXT2, lw=0.5); ax.axvline(0, color=TEXT2, lw=0.5); ax.set_aspect("equal")
    ax.set_xlabel("rubric, continuation 1 (minus state mean)"); ax.set_ylabel("rubric, continuation 2 (minus state mean)")
    ax.set_title(f"The action explains a little of the outcome\nwithin-state r = {r:.2f} ({len(rr)} actions)"); grid(ax, "both")
    save(fig, "or_outcome_reliability")


# =============================================================== phase 2d: test_mini

def _eval():
    p = FD / "eval_per_question.csv"
    return pd.read_csv(p) if p.exists() else None


SYS = [("dpo_random", "DPO random pairs", C["random"]), ("dpo_similarity", "DPO similarity", C["similarity"]),
       ("dpo_pred_T2", "DPO explainer (pred T2)", C["pred_T2"])]


def tm_overall():
    d = json.loads((RES / "phase2" / "eval" / "compare__dpo_pred_T2+dpo_similarity+dpo_random.json").read_text())["systems"]
    metrics = [("rubric", "all", "rubric coverage"), ("cite_support_rate", "all", "supported citations (NLI)"),
               ("grounded_sentence_rate", "all", "grounded sentences (NLI)")]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 1.9), sharey=True, gridspec_kw={"wspace": 0.3})
    for ax, (m, sub, title) in zip(axes, metrics):
        for i, (s, lab, c) in enumerate(SYS):
            v = d[s][m][sub]
            dot_ci(ax, -i, v["diff"], v["lo"], v["hi"], c)
            ax.text(v["diff"], -i - 0.3, f"{v['diff']:+.4f}", ha="center", va="top", fontsize=6.8, color=TEXT2)
        ax.axvline(0, color=TEXT2, lw=0.8); ax.set_title(title, fontsize=8.5); grid(ax, "x"); ax.set_ylim(-2.7, 0.4)
        ax.set_xlabel("difference vs released DR Tulu")
    axes[0].set_yticks([-i for i in range(len(SYS))], [x[1] for x in SYS]); axes[0].tick_params(axis="y", length=0)
    fig.suptitle("test_mini (776 unseen questions): no DPO model beats released DR Tulu (paired bootstrap 95% CI)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.1)
    save(fig, "tm_overall")


def tm_behaviour():
    d = json.loads((RES / "phase2" / "eval" / "compare__dpo_pred_T2+dpo_similarity+dpo_random.json").read_text())["systems"]
    metrics = [("tool_calls", "tool calls"), ("serper", "Google searches"), ("s2", "S2 paper searches"), ("words", "answer words"),
               ("citations", "distinct citations")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(8.4, 1.9), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        ref = d["dpo_pred_T2"]["behaviour"][m]["ref"]
        for i, (s, lab, c) in enumerate(SYS):
            v = d[s]["behaviour"][m]
            dot_ci(ax, -i, v["diff"], v["lo"], v["hi"], c, size=24)
        ax.axvline(0, color=TEXT2, lw=0.8); grid(ax, "x")
        ax.set_title(f"{title}\n(released: {ref:,.2f})" if ref < 100 else f"{title}\n(released: {ref:,.0f})", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks([-i for i in range(len(SYS))], [x[1] for x in SYS]); axes[0].tick_params(axis="y", length=0)
    fig.suptitle("Behaviour change vs released DR Tulu: the real rewards add Google searches, random pairs change nothing",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", y=1.13)
    save(fig, "tm_behaviour")


def tm_diff_dist():
    d = _eval()
    if d is None:
        SKIPPED.append("tm_diff_dist (needs figdata)"); return
    w = d.pivot(index="query_id", columns="system", values="rubric")
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    for s, lab, c in SYS:
        x = np.sort((w[s] - w["dr_tulu_released"]).dropna().values)
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, lw=1.4,
                label=f"{lab}: mean {x.mean():+.4f}, {np.mean(x > 0) * 100:.0f}% better / {np.mean(x < 0) * 100:.0f}% worse")
    ax.axvline(0, color=TEXT2, lw=0.6); ax.axhline(0.5, color=TEXT2, lw=0.4, ls=":")
    ax.set_xlim(-0.35, 0.35)
    ax.set_xlabel("per-question rubric: DPO model − released"); ax.set_ylabel("cumulative share of questions"); grid(ax, "both")
    ax.legend(fontsize=6.2, loc="upper left", bbox_to_anchor=(0.0, -0.25))
    ax.set_title("Per-question differences are wide and centred at 0")
    save(fig, "tm_per_question_diff")


def tm_length():
    d = _eval()
    if d is None:
        SKIPPED.append("tm_length (needs figdata)"); return
    x = d[d.system == "dr_tulu_released"].dropna(subset=["rubric", "words"])
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.scatter(x.words, x.rubric, s=5, color=GRAY, alpha=0.6, lw=0)
    b = pd.qcut(x.words, 8)
    g = x.groupby(b, observed=True).agg(w=("words", "mean"), r=("rubric", "mean"), s=("rubric", "sem"))
    ax.errorbar(g.w, g.r, yerr=1.96 * g.s, fmt="o-", color=TEXT, ms=3.5, lw=1.2, capsize=2)
    ax.set_xlabel("answer words (released DR Tulu, test_mini)"); ax.set_ylabel("rubric coverage")
    ax.set_title(f"Rubric vs answer length: weak across questions\n(Spearman ρ = {spearmanr(x.words, x.rubric)[0]:.2f})"); grid(ax, "both")
    save(fig, "tm_length_vs_rubric")


def tm_domains():
    d = json.loads((RES / "phase2" / "eval" / "compare__dpo_pred_T2+dpo_similarity+dpo_random.json").read_text())["systems"]
    subs = list(d["dpo_pred_T2"]["rubric"])
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(subs) + 0.9))
    for i, sub in enumerate(subs):
        for j, (s, lab, c) in enumerate(SYS):
            v = d[s]["rubric"][sub]
            dot_ci(ax, -i + (1 - j) * 0.22, v["diff"], v["lo"], v["hi"], c, size=20)
    ax.set_yticks([-i for i in range(len(subs))], [s.replace("domain: ", "  ") + f"  (n={d['dpo_pred_T2']['rubric'][s]['n']})" for s in subs])
    ax.tick_params(axis="y", length=0); ax.axvline(0, color=TEXT2, lw=0.8); grid(ax, "x")
    ax.set_xlabel("rubric coverage, DPO model − released DR Tulu (paired bootstrap 95% CI)")
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=l) for _, l, c in SYS[::-1]],
              loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
    ax.set_title("test_mini by domain (exploratory: 7 domains × 3 systems)")
    save(fig, "tm_by_domain")


# =============================================================== summary

def summary_panel():
    d1 = labels()
    ex = json.loads((RES / "phase2" / "explainer" / "eval__Qwen3-4B-Base.json").read_text())["results"]["all (CV)"]
    orc = json.loads((RES / "phase2" / "oracle" / "analysis.json").read_text())["results"]
    tm = json.loads((RES / "phase2" / "eval" / "compare__dpo_pred_T2+dpo_similarity+dpo_random.json").read_text())["systems"]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.3))
    ax = axes[0]
    vals = [(d1.p_T1 < .05).mean() * 100, (d1.p_T2 < .05).mean() * 100, d1.influential.mean() * 100]
    ax.bar(range(3), vals, color=[GRAY, BLUE, BLUE], width=0.6, zorder=2)
    for i, (v, ch) in enumerate(zip(vals, [5, 5, 9.75])):
        ax.hlines(ch, i - 0.35, i + 0.35, color=RED, lw=1.4, zorder=3); ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=7)
    ax.set_xticks(range(3), ["T1\nquality", "T2\ncontent", "either"]); ax.set_ylabel("sources significant (%)"); grid(ax)
    ax.legend(handles=[plt.Line2D([], [], color=RED, lw=1.4, label="chance")], loc="upper left", fontsize=6.5, frameon=False)
    ax.set_title("(a) Influence is sparse,\nand about content", fontsize=8.5)
    ax = axes[1]
    for i, (k, lab, c) in enumerate([("explainer", "explainer", C["explainer"]), ("features_logreg", "features", C["features"]), ("similarity", "similarity", C["similarity"])]):
        v = ex["influential"][k]; dot_ci(ax, -i, v["est"], v["lo"], v["hi"], c)
    ax.axvline(0.5, color=TEXT2, lw=0.8); ax.set_yticks([0, -1, -2], ["explainer", "features", "similarity"]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("AUROC, influential"); grid(ax, "x"); ax.set_title("(b) …and partly predictable", fontsize=8.5)
    ax = axes[2]
    for i, (out, lab) in enumerate([("cite", "cited share"), ("rubric", "final rubric")]):
        for j, (k, c) in enumerate([("V_pred_T2", C["pred_T2"]), ("V_similarity", C["similarity"])]):
            v = orc[out][f"{k} spearman"]; dot_ci(ax, -i + (0.5 - j) * 0.3, v["est"], v["lo"], v["hi"], c, size=22)
    ax.axvline(0, color=TEXT2, lw=0.8); ax.set_yticks([0, -1], ["cited share", "final rubric"]); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Line2D([], [], color=C["pred_T2"], marker="o", lw=2, label="explainer"),
                       plt.Line2D([], [], color=C["similarity"], marker="o", lw=2, label="similarity")], fontsize=6.5, loc="lower right")
    ax.set_xlabel("within-state Spearman"); grid(ax, "x"); ax.set_title("(c) As a reward it predicts\ncitation, not quality", fontsize=8.5)
    ax = axes[3]
    for i, (s, lab, c) in enumerate(SYS[::-1]):
        v = tm[s]["rubric"]["all"]; dot_ci(ax, -i, v["diff"], v["lo"], v["hi"], c)
    ax.axvline(0, color=TEXT2, lw=0.8); ax.set_yticks([0, -1, -2], ["explainer", "similarity", "random"]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Δ rubric vs released (test_mini)"); grid(ax, "x"); ax.set_title("(d) DPO: no quality gain", fontsize=8.5)
    fig.tight_layout(w_pad=2.2)
    save(fig, "summary_four_panel")


# =============================================================== schematics

def _box(ax, x, y, w, h, text, fc="#ffffff", ec=AXIS, color=TEXT, fs=7.5, bold=False, lw=0.9):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, zorder=3,
            fontweight="bold" if bold else "normal")


def _arrow(ax, x0, y0, x1, y1, color=TEXT2, lw=0.9, style="-|>"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, color=color, lw=lw, zorder=1,
                                 shrinkA=0, shrinkB=0))


def schematic_deletion():
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.set_xlim(0, 14.8); ax.set_ylim(0, 6.5); ax.axis("off")
    # shared prefix
    y0 = 2.55
    _box(ax, 0.1, y0, 0.9, 0.7, "query", fs=7)
    _box(ax, 1.3, y0, 0.9, 0.7, "step 1")
    _box(ax, 2.5, y0, 0.9, 0.7, "step 2")
    _arrow(ax, 1.0, y0 + 0.35, 1.3, y0 + 0.35); _arrow(ax, 2.2, y0 + 0.35, 2.5, y0 + 0.35)
    _box(ax, 3.7, y0 - 0.35, 2.2, 1.4, "", ec=TEXT2)
    ax.text(4.8, y0 + 1.2, "step t: search results", ha="center", fontsize=7, color=TEXT2)
    for i, (lab, fc) in enumerate([("d1", "#ffffff"), ("d2", "#e7f1fb"), ("d3", "#ffffff")]):
        _box(ax, 3.85 + i * 0.68, y0 - 0.15, 0.55, 0.75, lab, fc=fc, ec=BLUE if lab == "d2" else AXIS, fs=7.5)
    _arrow(ax, 3.4, y0 + 0.35, 3.7, y0 + 0.35)
    ax.annotate("", xy=(0.1, 1.85), xytext=(5.9, 1.85), arrowprops=dict(arrowstyle="<->", color=TEXT2, lw=0.7))
    ax.text(3.0, 1.55, "identical prefix (byte-for-byte) in both arms", ha="center", fontsize=6.8, color=TEXT2)
    # arms
    for k, (yy, lab, col, note) in enumerate([(4.55, "KEEP  (nothing removed)", GRAY, "noise floor: how much two\nruns differ anyway"),
                                              (0.35, "DELETE  (d2 removed; blocked later)", BLUE, "effect = difference beyond\nthe KEEP–KEEP noise")]):
        _arrow(ax, 5.9, y0 + 0.35, 6.6, yy + 0.45, color=col, lw=1.2)
        ax.text(6.7, yy + 1.05, lab, fontsize=7.5, color=col, fontweight="bold")
        for j in range(6):
            _box(ax, 6.7 + j * 0.62, yy, 0.5, 0.9, f"run\n{j + 1}", ec=col, fs=6.2)
        _arrow(ax, 10.45, yy + 0.45, 10.95, yy + 0.45, color=col)
        _box(ax, 10.95, yy + 0.05, 1.05, 0.8, "6 final\nanswers", ec=col, fs=6.8)
    _box(ax, 12.3, 1.95, 2.4, 1.9, "per source:\nT1 Δ rubric\nT2 claim drift\nT4, T5, T7\npermutation p-values", fc="#f9f9f9", fs=6.6)
    _arrow(ax, 12.0, 5.0, 12.9, 3.75); _arrow(ax, 12.0, 0.8, 12.9, 2.05)
    if not SLIDES:
        ax.text(0.1, 6.35, "Source deletion: does removing one retrieved source change the final answer?", fontsize=9.5,
                fontweight="bold")
    save(fig, "schematic_deletion_design")


def schematic_pipeline():
    fig, ax = plt.subplots(figsize=(7.6, 2.3))
    ax.set_xlim(0, 15.5); ax.set_ylim(0, 4.4); ax.axis("off")
    steps = [("Phase 1\nsource deletion", "2,079 sources\n17.5k agent runs\nT1, T2 labels", GRAY),
             ("Phase 2a\nexplainer", "Qwen3-4B + LoRA\npredicts influence\nfrom the prefix", BLUE),
             ("Phase 2b\nstep-level DPO", "reward = Σ pred T2\nof an action's sources\n(+ similarity, random)", BLUE),
             ("Phase 2c\noracle rollouts", "do high-reward\nactions give better\nanswers?", VIOLET),
             ("Phase 2d\ntest_mini", "776 unseen questions\nrubric, grounding,\nbehaviour", VIOLET)]
    w, gap = 2.75, 0.3
    for i, (t, body, col) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        _box(ax, x, 2.45, w, 0.95, t, ec=col, fs=8, bold=True, lw=1.4)
        _box(ax, x, 0.5, w, 1.65, body, fc="#f9f9f9", ec=AXIS, fs=6.6)
        if i:
            _arrow(ax, x - gap, 2.92, x, 2.92, color=TEXT2, lw=1.1)
    if not SLIDES:
        ax.text(0.1, 3.95, "CausalTrace: from measured causal influence to a search reward", fontsize=9.5, fontweight="bold")
    save(fig, "schematic_pipeline")


FIGS = [schematic_deletion, schematic_pipeline, p1_noise_vs_effect, p1_sig_rates, p1_pvalues, p1_influence_by_group, p1_rank, p1_t1_vs_t2, p1_reliability, p1_pilot_k,
        ex_metrics, ex_domains, ex_strata, ex_roc, ex_lift, ex_calibration, ex_t2_binned,
        dpo_training, dpo_count_confound, dpo_reward_agreement,
        or_scores, or_chain, or_reliability,
        tm_overall, tm_behaviour, tm_diff_dist, tm_length, tm_domains, summary_panel]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    want = sys.argv[1:]
    for f in FIGS:
        if want and not any(w in f.__name__ for w in want):
            continue
        try:
            global RNG
            RNG = np.random.default_rng(20261205)  # per-figure seed: each figure is reproducible on its own
            f()
        except Exception as e:  # keep going; report at the end
            SKIPPED.append(f"{f.__name__}: {type(e).__name__}: {e}")
    print("made", len(MADE), MADE)
    print("skipped", SKIPPED)


if __name__ == "__main__":
    main()
