"""Phase 2 figures (local, matplotlib). Reads the small summaries copied to results/phase2/ from Babel:
  oracle/analysis.json, eval/compare__*.json, dpo/train_log__<pairs>.jsonl, explainer/eval__Qwen3-4B-Base.json
Writes docs/figures/*.png.

  python3 scripts/make_figures.py

Colours follow the entity everywhere (same system = same colour in every figure): pred_T2 blue, similarity orange,
random aqua; scores that are not DPO rewards are gray. Palette: the dataviz reference categorical slots 1-3.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase2"
OUT = ROOT / "docs" / "figures"
TEXT, TEXT2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
COL = {"pred_T2": "#257de0", "similarity": "#f47230", "random": "#00b894"}
plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})


def dot_ci(ax, y, est, lo, hi, color, size=34):
    ax.hlines(y, lo, hi, color=color, lw=2, zorder=2)
    ax.scatter([est], [y], s=size, color=color, edgecolor="white", linewidth=2, zorder=3)


def fig_oracle():
    d = json.loads((RES / "oracle" / "analysis.json").read_text())
    rows = [("V_pred_T2", "pred_T2 (explainer; DPO reward)", COL["pred_T2"]),
            ("V_similarity", "similarity (baseline reward)", COL["similarity"]),
            ("V_features", "simple features (ridge)", GRAY), ("V_pred_T1", "pred_T1 (explainer)", GRAY),
            ("V_random", "random", GRAY)]
    panels = [("rubric", "Final-answer rubric"), ("cite", "Share of the candidate's sources cited")]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6), sharey=True)
    for ax, (out, title) in zip(axes, panels):
        r = d["results"][out]
        for i, (k, _, c) in enumerate(rows):
            v = r[f"{k} spearman"]
            dot_ci(ax, -i, v["est"], v["lo"], v["hi"], c)
        ax.axvline(0, color=TEXT2, lw=0.8, zorder=1)
        ax.set_xlim(-0.2, 0.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(f"{title}\n({r['n_states']} states)", fontsize=9, loc="left")
        ax.set_xlabel("within-state Spearman (95% CI)")
    axes[0].set_yticks([-i for i in range(len(rows))], [lab for _, lab, _ in rows])
    axes[0].tick_params(axis="y", length=0)
    fig.suptitle("Oracle check: decision-time scores vs what the action did downstream", x=0.01, ha="left",
                 fontsize=10, y=1.08)
    fig.savefig(OUT / "oracle_scores.png")
    plt.close(fig)


def fig_testmini():
    systems = {}
    for p in sorted((RES / "eval").glob("compare__*.json")):
        d = json.loads(p.read_text())
        if d.get("ref", "dr_tulu_released") != "dr_tulu_released":  # direct system-vs-system files: not this chart
            continue
        for s, v in d["systems"].items():
            systems[s] = v  # later files (more systems) overwrite earlier ones with the same numbers
    names = [s for s in ("dpo_pred_T2", "dpo_similarity", "dpo_random") if s in systems]
    subs = list(systems[names[0]]["rubric"])
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(subs) + 0.9))
    off = {n: (j - (len(names) - 1) / 2) * 0.22 for j, n in enumerate(names)}
    for i, sub in enumerate(subs):
        for n in names:
            v = systems[n]["rubric"].get(sub)
            if v:
                dot_ci(ax, -i + off[n], v["diff"], v["lo"], v["hi"], COL[n.replace("dpo_", "")], size=26)
    labels = [s.replace("domain: ", "  ") + f"  (n={systems[names[0]]['rubric'][s]['n']})" for s in subs]
    ax.set_yticks([-i for i in range(len(subs))], labels)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=TEXT2, lw=0.8, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("rubric coverage, DPO model minus released DR Tulu (paired bootstrap 95% CI)")
    if len(names) > 1:
        ax.legend(handles=[plt.Line2D([], [], color=COL[n.replace("dpo_", "")], marker="o", lw=2,
                                      label=n.replace("dpo_", "DPO ")) for n in names],
                  frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_title("test_mini (776 questions): DPO vs released DR Tulu", fontsize=10, loc="left")
    fig.savefig(OUT / "testmini_rubric.png")
    plt.close(fig)


def fig_dpo_val():
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for k in ("pred_T2", "similarity", "random"):
        p = RES / "dpo" / f"train_log__{k}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in open(p)]
        rows = [r for r in rows if "val_acc" in r and r.get("step", 0) > 0]  # step 0: policy == reference, all ties
        xs, ys = [r["step"] for r in rows], [r["val_acc"] for r in rows]
        ax.plot(xs, ys, color=COL[k], lw=2, marker="o", ms=4, label=k)
        ax.annotate(k, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=TEXT)
    ax.axhline(0.5, color=TEXT2, lw=0.8, ls="--")
    ax.text(12, 0.495, "chance", fontsize=7, color=TEXT2, va="top")
    ax.set_ylim(0.35, 0.75)
    ax.set_xlabel("optimizer step (91 = 2 epochs)")
    ax.set_ylabel("held-out pair accuracy (80 pairs)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_title("DPO: preferences do not generalize to held-out states", fontsize=10, loc="left")
    fig.savefig(OUT / "dpo_val_acc.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_oracle()
    fig_testmini()
    fig_dpo_val()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
