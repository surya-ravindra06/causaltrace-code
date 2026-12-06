<h1 align="center">CausalTrace</h1>

<p align="center">
  <b>Measuring and Predicting the Causal Influence of Retrieved Sources in Deep-Research Agents</b>
</p>

<p align="center">
  Ravindra Telidevara &nbsp;·&nbsp; Janmay Panchal<br>
  Carnegie Mellon University
</p>

<p align="center">
  <a href="https://surya-ravindra06.github.io/causaltrace/"><img alt="Project page" src="https://img.shields.io/badge/project-page-2563eb"></a>
  <a href="docs/talk/CausalTrace_talk_slides.pdf"><img alt="Talk slides" src="https://img.shields.io/badge/talk-slides-0f9d7a"></a>
  <a href="docs/EXPERIMENTS.md"><img alt="Experiment record" src="https://img.shields.io/badge/docs-experiment%20record-64748b"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-blue">
</p>

<p align="center">
  <img src="docs/figures/paper/schematic_deletion_design.png" width="88%" alt="Source deletion: keep and delete arms resume from a byte-identical trajectory prefix">
</p>

Deep-research agents read many sources before they answer, and we tend to read their citations as a record of which
sources shaped the answer. **CausalTrace tests that claim by experiment.** We remove one retrieved source at a time
from a deep-research agent's trajectory, rerun the agent many times with and without it, and measure what changes.
We then ask whether a model can predict which sources will matter, and whether that prediction works as a reward for
training the agent to search better.

## TL;DR

| | Finding | Number |
|---|---|---|
| 🎲 | **The agent barely agrees with itself.** Two runs from the same point already differ in most of their claims; deleting a source adds very little on top. | claim drift 0.753 between runs vs **+0.010** from a deletion |
| 🔍 | **Influence is real but sparse, and it is about content.** Sources change *what* the answer says far more often than *how good* it is. | **17.5%** of 2,079 sources influential (chance 9.75%); content 13.8%, quality 5.1% (chance 5%) |
| 📎 | **A citation is not proof of influence.** Most cited sources make no detectable difference; uncited ones almost never do. | cited 21.4% vs uncited 8.2% influential |
| 🧠 | **Influence is partly predictable** from the trajectory prefix alone, well beyond relevance. | explainer AUROC **0.676** vs 0.545 for query similarity |
| 🏋️ | **As a training reward it does not help.** Step-level DPO toward influential sources gives no gain on 776 unseen questions and is indistinguishable from a random-pairs control. | Δ rubric **+0.008** [−0.001, +0.017]; random pairs +0.004 |
| 🔗 | **Why:** high-reward actions are the ones whose sources get *cited*, and being cited is unrelated to answer quality. | score→cited +0.24; cited→quality +0.03 |

Every number in this README is regenerated from the released files by
[`scripts/summarize_results.py`](scripts/summarize_results.py) (output: [`results/SUMMARY.md`](results/SUMMARY.md)).

---

## Contents

1. [The question](#1-the-question)
2. [What we did](#2-what-we-did)
3. [Results](#3-results)
4. [Repository guide](#4-repository-guide)
5. [Reproducing the results](#5-reproducing-the-results)
6. [Data](#6-data)
7. [Safeguards and limitations](#7-safeguards-and-limitations)
8. [Compute and cost](#8-compute-and-cost)
9. [Citation and acknowledgements](#9-citation-and-acknowledgements)

---

## 1. The question

A deep-research agent such as DR Tulu answers an open research question by searching repeatedly (paper snippets,
web results, browsed pages) and then writing a long, cited answer. Citations are text the agent writes; nothing checks
that a cited source actually shaped the answer, or that an uncited one did not. We ask three questions:

1. **Measure.** If a retrieved source is removed, does the final answer change? How often, and in what way?
   Is "cited" a good proxy for "mattered"?
2. **Predict.** Can a model predict a source's causal influence from what the agent has seen so far (question,
   trajectory prefix, the source), without rerunning the agent?
3. **Reward.** Does that prediction work as a step-level reward that teaches the agent to pick better searches?

## 2. What we did

<p align="center"><img src="docs/figures/paper/schematic_pipeline.png" width="92%" alt="Five-stage pipeline"></p>

**Testbed.** Agent: [DR-Tulu-8B](https://huggingface.co/rl-research/DR-Tulu-8B) with its own MCP tool stack
(Semantic Scholar snippet search, Google search via Serper, browsing via Jina + a Qwen3-8B reader) and its ResearchQA
decoding settings (temperature 1.0, up to 10 tool calls). Data: [ResearchQA](https://huggingface.co/datasets/realliyifei/ResearchQA),
open research questions with expert-style rubrics: 300 questions (6 domains × 50) for measurement, 988 more for
training states, and the untouched 776-question `test_mini` split for the final evaluation. Judge: the official
ResearchQA rubric-coverage prompt, with Gemini 3.8 Flash as the judge model, identical for every run in every phase.

| Phase | What happens | Scale |
|---|---|---|
| **1. Source deletion** | For each question, one base trajectory. At up to 3 search steps, pick sources that first appear there (one cited in the base answer, one uncited, one random). Fork the byte-identical prefix: a **keep** arm (nothing removed) and a **delete** arm (the source cut from that step's results and blocked from all later ones), 6 continuations each. Measure the change *beyond* keep-vs-keep noise with exact permutation tests. | 2,079 sources, 297 questions, 17.5k agent runs, all judged |
| **2a. Explainer** | Qwen3-4B-Base + LoRA reads question + trajectory prefix + source and predicts influence (binary), content change (T2) and quality change (T1). 5-fold CV grouped by source survey; compared with decision-time baselines. | 2,079 labelled sources |
| **2b. Step-level DPO** | At states where DR Tulu is about to search, sample 6 candidate searches, run them, score each by the summed predicted influence of its new sources, and build count-matched chosen/rejected pairs. Train LoRA-DPO on DR Tulu with three rewards: explainer (predicted T2), query similarity, random pairs. | 2,500 states, 15,000 candidates, ~808 pairs per reward |
| **2c. Oracle check** | Test the reward directly: at new states, take 3–4 comparable candidate searches, roll released DR Tulu to the end twice from each, and correlate every score with the final rubric and with what gets cited. | 200 states, 707 actions, 1,414 continuations |
| **2d. Evaluation** | All four systems on ResearchQA `test_mini`, same environment, paired bootstrap: rubric coverage, citation grounding (local NLI), behaviour. | 4 × 776 runs |

**Metrics (phase 1).** For a source at step *t*, with keep runs A and delete runs B:
**T1 (quality)** = mean rubric coverage(A) − mean coverage(B); **T2 (content)** = claims are extracted from every
answer and matched across answers with an NLI model (DeBERTa-v3-large over the top-5 candidates by Qwen3-Embedding
similarity); drift = 1 − claim F1; T2 = mean drift over A×B pairs − mean drift over A×A pairs (the noise floor).
We also record next-query shift (T4), later-retrieval divergence (T5) and tool-call change (T7). A source is
**influential** if T1 or T2 is significant at 0.05 (exact permutation test over all 924 splits of the 12 runs), a
nominal chance rate of 9.75%. Full definitions: [`docs/EXPERIMENTS.md` §3](docs/EXPERIMENTS.md).

## 3. Results

### 3.1 Measuring influence (phase 1)

<p align="center">
  <img src="docs/figures/paper/p1_noise_vs_effect.png" width="40%" alt="Keep-keep drift vs keep-delete drift">
  &nbsp;
  <img src="docs/figures/paper/p1_significance_rates.png" width="55%" alt="Share of sources significant per metric">
</p>

| Metric | Mean | SD | Sites with p < 0.05 |
|---|---|---|---|
| T1 rubric change (quality) | +0.005 | 0.047 | 5.1% (chance 5%) |
| **T2 claim drift beyond noise (content)** | +0.010 | 0.029 | **13.8%** |
| T4 next-query shift | +0.004 | 0.080 | 4.8% |
| T5 retrieval divergence | +0.005 | 0.081 | 3.7% |
| T7 change in tool calls | +0.038 | 0.251 | 0.7% |
| **Influential** (T1 or T2) | | | **17.5%** (chance 9.75%) |

- **Noise dwarfs the effect.** Two keep continuations from the same prefix share only about a quarter of their claims
  (mean drift 0.753); deleting a source raises this to 0.763. Comparing single runs of an agent is meaningless.
- **Content, not quality.** Only T2 is clearly above chance. Among T2-significant sources, removing the source
  *improved* the rubric about as often as it hurt it (T1 > 0 in 54.5% of 286).
- **Where influence lives.** Cited sources 21.4% vs uncited 8.2% (chance); Semantic Scholar snippets 19.3% vs Google
  results 6.8%; retrieval ranks 1–2 20.5% vs rank ≥ 6 4.7%; early 19.4% / middle 18.1% / late 14.5% steps.

<p align="center"><img src="docs/figures/paper/p1_influence_by_group.png" width="62%" alt="Influential rate by group"></p>

### 3.2 Predicting influence (explainer)

| Target (metric) | Explainer | Similarity | Rank | Features | Cited (ref.) | Explainer − similarity |
|---|---|---|---|---|---|---|
| Influential (AUROC) | **0.676** [0.644, 0.707] | 0.545 | 0.584 | 0.658 | 0.597 | +0.131 [+0.086, +0.175] |
| T2 content (Spearman) | **0.243** [0.194, 0.294] | 0.059 | 0.101 | 0.221 | 0.210 | +0.185 [+0.123, +0.250] |
| T1 quality (Spearman) | 0.028 [−0.021, 0.079] | 0.066 | 0.014 | 0.044 | 0.010 | −0.038 [−0.097, +0.026] |

Out-of-fold over 2,079 sources (5 folds grouped by source survey, query-clustered bootstrap CIs). "Features" = a
logistic/ridge model on rank, step, tool, number of results, length and similarity; "Cited" uses the final answer and
is not available at decision time.

<p align="center">
  <img src="docs/figures/paper/ex_lift_quintiles.png" width="42%" alt="Influential rate by predicted quintile">
  &nbsp;
  <img src="docs/figures/paper/ex_metrics_vs_baselines.png" width="55%" alt="Explainer vs baselines">
</p>

- The explainer's top fifth is 33.7% influential, the bottom fifth 8.9%. On the original held-out split (60 unseen
  questions) it reaches AUROC 0.693 vs 0.516 for similarity.
- A six-feature model gets most of the way (0.658): much of the predictable signal is structural (rank, step, tool).
  Stacking the explainer on it adds +0.016 [−0.004, +0.035] AUROC, though the explainer carries some unique T2 signal
  (partial Spearman 0.116 [0.064, 0.168]).
- Nothing predicts the quality effect T1. Pre-registered gate: influence passes, T1 fails → **DPO reward = predicted T2**.

### 3.3 Influence as a reward (step-level DPO)

<p align="center"><img src="docs/figures/paper/dpo_training_curves.png" width="85%" alt="DPO training curves"></p>

| Reward | Train pair accuracy, epoch 2 (mean / max per batch) | Final held-out pair accuracy (80 pairs, ±0.11) |
|---|---|---|
| explainer (predicted T2) | 0.90 / 1.00 | 0.51 |
| query similarity | 0.88 / 1.00 | 0.55 |
| random pairs (control) | 0.90 / 1.00 | 0.59 |

All three policies fit their training pairs but the preference does not generalize to new states. Pairs compare
searches with the same tool and the same number of new results: without this, a summed similarity reward picked the
action with *more* results in 98.6% of pairs (see `docs/figures/paper/dpo_reward_vs_count.png`).

### 3.4 Why the reward fails (oracle check)

<p align="center"><img src="docs/figures/paper/or_reward_chain.png" width="88%" alt="Score to citation holds; citation to quality does not"></p>

| Score (mean within-state Spearman, 95% CI) | Final rubric (184 states) | Share of the action's sources cited (171 states) |
|---|---|---|
| explainer, predicted T2 (DPO reward) | +0.017 [−0.075, +0.107] | **+0.238 [+0.144, +0.329]** |
| explainer, predicted T1 | +0.041 [−0.054, +0.134] | +0.053 [−0.037, +0.145] |
| query similarity | +0.040 [−0.055, +0.131] | +0.038 [−0.059, +0.139] |
| simple-feature model | +0.043 [−0.054, +0.135] | **+0.334 [+0.239, +0.424]** |
| random | −0.013 [−0.102, +0.084] | −0.019 [−0.113, +0.072] |

The explainer predicts what the agent will *use* (cite), and in this agent citation is unrelated to quality (rubric vs
cited share +0.03). The action does matter a little: two continuations of the same action correlate at r = 0.24 within
a state, so a perfect scorer could reach about 0.62. Every cheap score is far below that.

### 3.5 Final evaluation on 776 unseen questions

| System | Rubric | Δ vs released [95% CI] | Δ vs random pairs | Cited statements supported (NLI) | Google searches / q | Answer words |
|---|---|---|---|---|---|---|
| released DR Tulu-8B | 0.7743 | – | – | 0.698 | 0.56 | 2,027 |
| DPO, random pairs (control) | 0.7785 | +0.0041 [−0.0040, +0.0122] | – | 0.693 | 0.56 | 2,028 |
| DPO, similarity reward | 0.7774 | +0.0031 [−0.0056, +0.0117] | −0.0010 [−0.0096, +0.0073] | 0.697 | 0.66 | 2,034 |
| DPO, explainer reward | 0.7823 | +0.0080 [−0.0012, +0.0168] | +0.0038 [−0.0051, +0.0129] | 0.696 | 0.66 | 2,002 |

<p align="center"><img src="docs/figures/paper/tm_overall.png" width="88%" alt="test_mini differences vs released DR Tulu"></p>

No DPO model significantly changes answer quality or grounding, and the explainer reward is not distinguishable from
either control. The preferences did reach behaviour: both real rewards add about 0.1 Google searches per question
(vs random pairs: explainer +0.097 [+0.006, +0.184], similarity +0.101 [+0.012, +0.192]), while random pairs change
nothing measurable. Answer length is unchanged, so the comparison is not a length artefact.

### 3.6 Takeaways

<p align="center"><img src="docs/figures/paper/summary_four_panel.png" width="95%" alt="Four-panel summary"></p>

1. **Measure agents against a noise baseline.** Run-to-run variation is far larger than any single source's effect.
2. **Source influence is real but sparse, and it is about content.** Citations overstate it.
3. **Influence is predictable, but it is not helpfulness.** As a reward it teaches an agent what it will use, not what
   makes the answer better.

All 29 figures, with a one-line message each: [`docs/figures/paper/README.md`](docs/figures/paper/README.md).

---

## 4. Repository guide

```
causaltrace-code/
├── README.md                    you are here
├── causaltrace/                 the experiment harness (Python package)
│   ├── config.py                single source of truth for every setting (paths, agent, decoding, judge, metrics, K)
│   ├── agent.py                 drives DR Tulu: base runs, resuming from a saved prefix, tool calls through the cache
│   ├── edits.py                 source deletion + blocking in later tool outputs (URL / S2 paper id / text hash)
│   ├── sources.py               parsing sources and citations out of tool outputs and answers
│   ├── generate.py              keep / delete / sham continuations per site, attempts, retries
│   ├── toolcache.py             atomic per-call tool cache (errors are never cached)
│   ├── data.py, io_utils.py     ResearchQA loading, query sets, atomic JSON writes
│   ├── manifest.py              per-batch manifest: config, decisions log, code snapshot
│   ├── scoring/                 judge (Gemini online + batch), claim extraction, T1–T7 metrics, permutation tests, labels
│   └── explainer/fmt.py         the explainer's input format (shared by training and DPO scoring)
├── scripts/                     entry points for every phase (generation, scoring, explainer, DPO, oracle, eval, figures)
├── slurm/                       the SLURM job scripts used on the cluster
├── tests/                       integration test on one query, judge smoke test, greedy replay check
├── envs/                        exact package versions (pip freeze) + env.sh template
├── results/                     released, text-free results: labels, evaluations, logs, figure tables (see results/README.md)
├── reports_pilot/               pilot reports that set the design (K choice, sham calibration)
└── docs/
    ├── EXPERIMENTS.md           ★ the complete record: design, data, metrics, evaluation, results, incidents, budget
    ├── SPEC_deletion_experiment.md   the original phase 1 specification
    ├── HARNESS.md               phase 1 operations: storage layout, how runs/judging/labels were executed, status log
    ├── PHASE2.md                phase 2 design and decision log (explainer, DPO, oracle, evaluation)
    ├── PHASE2_RESULTS.md        phase 2 result tables with source files
    ├── PHASE2_RUNBOOK.md        every phase 2 job as it was run (commands, job ids, incidents)
    ├── figures/paper/           29 paper figures (PNG + PDF) and their catalog
    └── talk/                    the 12-minute talk slides
```

**Where to start reading.** For the full story, read [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) top to bottom:
it states each research question, the design and why, the data each phase produced, how it was evaluated, the results,
every deviation from the plan, and the budget. For how a single run works in code, follow
`scripts/run_generation.py` → `causaltrace/generate.py` → `causaltrace/agent.py` + `causaltrace/edits.py`, then
`scripts/run_scoring.py` → `causaltrace/scoring/`.

| I want to… | Look at |
|---|---|
| see every number | [`results/SUMMARY.md`](results/SUMMARY.md) (regenerate: `python scripts/summarize_results.py`) |
| use the phase 1 dataset | `results/phase1/labels/sites__all__…_pairs_v1_k6__…parquet`, columns in [`results/README.md`](results/README.md) |
| understand a design decision | [`docs/EXPERIMENTS.md` §10](docs/EXPERIMENTS.md) (deviations), [`docs/PHASE2.md`](docs/PHASE2.md) (decision log) |
| see exactly how a job was run | [`docs/HARNESS.md`](docs/HARNESS.md) (phase 1), [`docs/PHASE2_RUNBOOK.md`](docs/PHASE2_RUNBOOK.md) (phase 2) |
| rebuild a figure | `python scripts/paper_figures.py <name>` |

## 5. Reproducing the results

### 5.1 From the released results (minutes, laptop)

```bash
git clone https://github.com/surya-ravindra06/causaltrace-code && cd causaltrace-code
pip install numpy pandas scipy scikit-learn matplotlib pyarrow
python scripts/summarize_results.py      # every headline number -> results/SUMMARY.md
python scripts/paper_figures.py          # all 29 figures -> docs/figures/paper/ (bootstrap figures take a few minutes)
```

### 5.2 The full pipeline (GPU cluster)

**Requirements.** 2 GPUs with ≥ 48 GB per generation job (DR-Tulu-8B and the Qwen3-8B browse reader, each served
by vLLM), 1 GPU for labels, explainer training and grounding, 1 × 48–80 GB GPU for DPO. API keys:
`S2_API_KEY` (Semantic Scholar), `SERPER_API_KEY` (Google search), `JINA_API_KEY` (browsing), and either
`GEMINI_API_KEY` (batch judge) or Vertex AI credentials (`GOOGLE_APPLICATION_CREDENTIALS`, `CT_GCP_PROJECT`).

**Setup.** See [`envs/README.md`](envs/README.md): clone DR Tulu at commit `9d7b037`, create the `dr_agent`, `judge`
and `train` environments from the pinned requirement files, and copy [`envs/env.sh.example`](envs/env.sh.example) to
`$P/env.sh`. The expected layout is `$P/causaltrace` (this repo), `$P/data` (all outputs; ResearchQA parquet files in
`$P/data/researchqa_raw/`), and `$P/env.sh`. Every path can be overridden with environment variables
(`P`, `D`, `CT_DATA`, `DR_TULU_AGENT_DIR`; SLURM scripts use `CT_ROOT` and are submitted from `$P`).

**Phase 1: source deletion** (details: [`docs/HARNESS.md`](docs/HARNESS.md))

Every SLURM job first checks that `causaltrace/SYNC_TOKEN` equals the `CT_SYNC_TOKEN` it was given, so a job never
runs stale code after a sync. Write any token once: `echo v1 > $P/causaltrace/SYNC_TOKEN`.

```bash
source $P/env.sh && cd $P
# generation: vLLM servers + MCP tool server + harness, one job per shard (6 shards in the paper)
sbatch --export=ALL,CT_SYNC_TOKEN=v1,CT_SHARD=0,CT_NS=6 causaltrace/slurm/full_gen.sbatch
# judge: rubric coverage + claim extraction (Gemini batch), resumable
sbatch --export=ALL,CT_SYNC_TOKEN=v1 causaltrace/slurm/full_judge.sbatch     # = run_scoring.py --stage judge --loop
# labels: claim matching (NLI), T1..T7, permutation tests; 12 shards, then merge
sbatch --export=ALL,CT_SYNC_TOKEN=v1,CT_LABEL_MAX_K=6,CT_PAIRS_TAG=pairs_v1_k6,CT_LABEL_ARGS="--shard 0 --num-shards 12" causaltrace/slurm/labels.sbatch
python causaltrace/scripts/merge_labels.py --scope all --num-shards 12
```

**Phase 2** (details and exact job parameters: [`docs/PHASE2_RUNBOOK.md`](docs/PHASE2_RUNBOOK.md))

| Step | Command (`train` env unless noted) |
|---|---|
| query sets | `python causaltrace/scripts/build_phase2_queries.py` |
| explainer data | `python causaltrace/scripts/export_explainer_data.py` |
| explainer training (5 folds, test split, final) | `python causaltrace/scripts/train_explainer.py --model Qwen3-4B-Base --holdout fold:K` (also `split:test`, `none`) |
| explainer evaluation + gate | `python causaltrace/scripts/eval_explainer.py --model Qwen3-4B-Base` and `explainer_extra.py` |
| DPO states + candidates (`dr_agent`) | `python causaltrace/scripts/dpo_sample.py --make-states --sources all`, then `--sample` (via `slurm/eval_gen.sbatch`) |
| candidate scoring + pairs | `python causaltrace/scripts/dpo_score_pairs.py --loop --shard i --num-shards 4`, then `--pairs-only` |
| DPO training | `python causaltrace/scripts/train_dpo.py --pairs pred_T2` (and `similarity`, `random`) |
| oracle rollouts (`dr_agent`) | `oracle_rollouts.py --select`, then `--run` (via `slurm/eval_gen.sbatch`); analysis: `oracle_analysis.py` |
| test_mini runs (`dr_agent`) | `slurm/eval_gen.sbatch` with `CT_TULU_MODEL=<merged model> CT_SYSTEM=<name> CT_QFILE=data/phase2/queries_test_mini.jsonl` |
| judge (`judge`), grounding (`dr_agent`) | `judge_eval.py --systems <name> --cap-usd <cap>`; `grounding_eval.py --systems <name>` |
| comparison | `python causaltrace/scripts/eval_compare.py --systems dpo_pred_T2,dpo_similarity,dpo_random` |
| figure tables + inventory | `python causaltrace/scripts/export_figure_data.py` |

Sampling runs at temperature 1.0, so reruns reproduce the statistics, not the exact trajectories. The tool cache
(shared by all phases) makes identical tool calls return identical results.

## 6. Data

**Released here** ([`results/`](results/README.md)): the phase 1 labels (one row per source with all statistics and
p-values), pilot labels, explainer evaluations and out-of-fold predictions, DPO candidate/source/pair tables and
training logs, oracle per-action tables and analysis, per-question test_mini scores for all four systems, and an
inventory of the raw data. These files contain ids and numbers only, no question, answer or source text.

**Not on GitHub** (about 10 GB, 150k files): every trajectory and retry attempt, the exact prefixes, the tool cache,
raw judge requests and responses, per-batch manifests with code snapshots, and the DPO / explainer model weights.
They are kept by the authors; contact us if you need them. Question texts and rubrics come from
[ResearchQA](https://huggingface.co/datasets/realliyifei/ResearchQA).

## 7. Safeguards and limitations

**Safeguards.** Byte-identical prefixes with a keep arm as the noise floor; exact permutation tests; a sham arm
(edit code path, nothing removed) and a blocking check (0 violations in 160 events) in the pilot; K chosen from the
pilot; survey-grouped cross-validation and an untouched test split for the explainer; decision rules (the explainer
gate, count matching, the oracle analysis plan) fixed before the corresponding results; random-pairs and similarity
controls trained identically; an untouched evaluation split with paired statistics; runs with any failed tool call
are never accepted. Full checklist: [`docs/EXPERIMENTS.md` §9](docs/EXPERIMENTS.md).

**Limitations.**
- *Noisy labels:* with 17.5% influential against a 9.75% nominal chance rate, roughly half of the positive labels may
  be false positives, which caps any predictor.
- *Quality effects are small:* T1 has split-half reliability r = 0.27 (3 vs 3 runs); 6 runs per arm cannot resolve
  them.
- *Scope:* one agent (DR-Tulu-8B), one benchmark (ResearchQA), an LLM judge checked across APIs but not against human
  ratings; the judge model replaces the benchmark's gpt-4.1-mini (prompts and parameters unchanged).
- *Small DPO runs:* about 730 training pairs and one seed per reward; one run per question per system in the final
  evaluation.

## 8. Compute and cost

| Item | Amount |
|---|---|
| Agent runs | 18,590 phase 1 runs (pilot + full), 3,104 test_mini runs, 1,414 oracle continuations, 988 DPO-state base runs, 15,000 executed candidate actions |
| GPUs | NVIDIA RTX A6000 48 GB (plus 80/96 GB GPUs on a preemptible partition), CMU Babel cluster, 2026-11-29 → 12-06 |
| Judge | phase 1 ≈ $171 (Gemini batch, ~190M tokens); phase 2 $29.60 (batch + Vertex AI) |
| Explainer, DPO, grounding, claim matching | local GPUs, no API cost |

## 9. Citation and acknowledgements

```bibtex
@misc{telidevara2026causaltrace,
  title  = {CausalTrace: Measuring and Predicting the Causal Influence of Retrieved Sources in Deep-Research Agents},
  author = {Telidevara, Ravindra and Panchal, Janmay},
  year   = {2026},
  url    = {https://github.com/surya-ravindra06/causaltrace-code}
}
```

We build on [DR Tulu](https://github.com/rlresearch/dr-tulu) (agent, tools and model) and
[ResearchQA](https://huggingface.co/datasets/realliyifei/ResearchQA) (questions, rubrics and the coverage judge).
Experiments ran on CMU's Babel cluster. Code and experiments were developed with Claude Code as a coding agent.

Code is released under the [MIT License](LICENSE). Project page: <https://surya-ravindra06.github.io/causaltrace/>.
