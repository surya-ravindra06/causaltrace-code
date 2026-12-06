# CausalTrace: the complete experiment record

Authors: Ravindra Telidevara, Janmay Panchal. Experiments run on CMU Babel, 2026-11-29 → 2026-12-06.
Last updated: 2026-12-05 21:45 UTC. All planned experiments are complete.

This document is the single end-to-end account: what we asked, how each experiment was designed, what data it
produced, how it was measured and evaluated, what came out, and what we changed along the way. The detailed
companion docs are:

| Doc | Content |
|---|---|
| [`SPEC_deletion_experiment.md`](SPEC_deletion_experiment.md) | the original phase 1 spec (source of truth for the deletion design) |
| [`HARNESS.md`](HARNESS.md) | phase 1 harness, storage layout, run commands, phase 1 deviations |
| [`PHASE2.md`](PHASE2.md) | phase 2 design and decision log (explainer, DPO, oracle, evaluation) |
| [`PHASE2_RESULTS.md`](PHASE2_RESULTS.md) | phase 2 result tables with source files |
| [`PHASE2_RUNBOOK.md`](PHASE2_RUNBOOK.md) | every phase 2 job as run (IDs, commands, incidents) |
| [`figures/paper/`](figures/paper/) | paper figures (`scripts/paper_figures.py`); early figures in `figures/*.png` (`scripts/make_figures.py`) |

---

## 0. Summary

| Phase | Question | Status | Main result |
|---|---|---|---|
| 1. Source deletion | How much does each retrieved source causally change a deep-research agent's answer? | done | 2,079 sources tested (K=6 vs 6 continuations each). 17.5% are influential (chance ≈ 9.75%); the effect lives in claim drift (T2, 13.8% significant), almost never in rubric quality (T1, 5.1%, about chance). Sources the agent never cites are rarely influential (8%). |
| 2a. Explainer | Can influence be predicted at decision time, without reruns? | done | Yes, modestly: AUROC 0.676 for "influential" vs 0.545 for query similarity (+0.131 [0.086, 0.175]); Spearman 0.243 for T2. T1 is not predictable by anything. A logistic regression on cheap features gets most of the way (0.658). |
| 2b. Step-level DPO | Does the explainer work as a reward for DR Tulu's search actions? | trained (3 models) | Policies fit their training pairs (acc 0.9–1.0) but held-out pair accuracy stays near chance (0.51 pred_T2, 0.55 similarity, 0.59 random). |
| 2c. Oracle check | When the agent takes a high-reward action, does the final answer improve? | done | No score (explainer, similarity, features, random) ranks actions by final rubric (all within ±0.05). The explainer does rank them by how much of their content gets cited (+0.24 vs +0.04 for similarity), and citation is unrelated to rubric (+0.03). |
| 2d. test_mini evaluation | Does any DPO model beat released DR Tulu on unseen questions? | done (4 systems) | No. pred_T2 +0.008 [−0.001, +0.017], similarity +0.003, random pairs +0.004, all n.s. pred_T2 vs random +0.004 [−0.005, +0.013]. Grounding unchanged everywhere. The real rewards (not random) add about 0.1 Google searches per question. |

**The story:** causal influence of a source is real but sparse, shows up as *what the answer says* rather
than *how good it is*, and is partly predictable from the trajectory. A reward built on it steers the agent
toward sources it will cite, which does not translate into better answers. Step-level DPO with that reward changes
the agent's behaviour a little but not its answer quality, and is not distinguishable from a random-pairs control.
The oracle check explains why.

---

## 1. Research questions

1. **Measurement.** For each source a deep-research agent retrieves, does removing it change the final answer,
   and by how much? How often do sources matter, and is "cited in the answer" a good proxy for "mattered"?
2. **Predictability.** Can a model predict a source's causal influence from what the agent has seen so far
   (question + trajectory prefix + the source), without re-running the agent?
3. **Use as a training signal.** Can that prediction serve as a step-level reward that makes the agent pick
   better search actions?

Questions 1–2 are the core contribution; question 3 was planned as a bonus and is reported either way.

---

## 2. Shared setup (all phases)

### 2.1 Agent
- **DR-Tulu-8B** (`rl-research/DR-Tulu-8B`, pinned revision `80181f15…`), served by vLLM on one GPU,
  `--max-model-len 40960`.
- Browse helper **Qwen3-8B** (pinned revision `b968826d…`) on a second GPU.
- DR Tulu's own MCP tool backend and its `auto_search_sft` workflow with the settings from its ResearchQA
  evaluation:
  - `dataset_name=researchqa`;
  - temperature 1.0 and max 16,000 tokens;
  - up to 10 tool calls;
  - browse through Jina.
- **Tools:**
  - `snippet_search` = Semantic Scholar paper snippets (S2 API, at most 0.85 req/s across all jobs);
  - `google_search` = Serper.dev;
  - `browse_webpage` = Jina + Qwen3-8B reader.

  DR Tulu almost always uses S2 on ResearchQA. On test_mini it made about 2.6 S2 calls, 0.6 Google calls and 0.02
  browses per question.
- **Harness changes** (all documented in each run's manifest):
  - every tool call goes through a cache with atomic writes;
  - S2 429s and Jina errors are retried, never turned into fake "no results", and never cached;
  - a run with any failed tool call is never accepted: retry, then a new attempt;
  - each attempt is stored and never overwritten.

### 2.2 Data: ResearchQA
- `realliyifei/ResearchQA`. Open-ended research questions generated from survey papers. Each question has a
  rubric of about 7.5 yes/no-style items covering information, depth and citation.
- **Phase 1 set:** 300 questions, 6 domains × 50. Business & Economics was dropped because it had too few
  questions outside test_mini.
  - 80/20 train/test split, grouped by source survey: 240 train / 60 test.
  - 10 of the 300 are pilot questions.
  - test_mini (776 questions) is excluded and never touched until the final evaluation (section 8).
- **Phase 2 DPO-state set:** 988 further ResearchQA questions, balanced over the 6 domains. The pool is the full
  set minus test_mini, test, valid and our 300.

### 2.3 Judge
- **Rubric coverage**, the official ResearchQA scorer logic (`compute_coverage.py` prompt, copied verbatim):
  - each rubric item is rated Not at all / Barely / Moderately / Mostly / Completely, mapped to 0, 0.25, 0.5,
    0.75, 1;
  - coverage = mean over items;
  - cite tags are stripped first, as the official evaluation does.
- **Judge model:** `gemini-3.8-flash` replaces the spec's gpt-4.1-mini. Only the model changed: prompts, temperature
  0, and one user message are unchanged.
  - It runs as the Gemini batch API (50% price), or as Vertex AI online.
  - Batch and online were checked against each other on 50 pilot runs. The batch-vs-reference agreement was the
    same as online-vs-reference (`reports/judge_equiv__2026-12-02T014856.json`).
  - The same judge (tag `rubric_v1_gemini38flash`) scores every run in every phase.
- **Claim extraction** for T2 uses the same model and the spec's FActScore-style prompt, verbatim.

### 2.4 Infrastructure
- **Babel cluster:**
  - dei-group A6000 nodes, plus the preempt partition (any 48/80/96 GB GPU);
  - every job is submitted to both, under one name; the first to start cancels the others and takes a lock;
  - query locks let several jobs share one query list without duplicates.
- **Code:** synced from the Mac with a sync token. Every manifest stores the code tarball it ran.

---

## 3. Phase 1: the source-deletion experiment

### 3.1 Design
For each question, DR Tulu produces one **base trajectory**. At up to 3 search steps (early, middle, late) we pick
up to 3 sources that first appear at that step, about 7 sites per query:
- one cited in the base answer;
- one uncited;
- one random.

For each site (query, step t, source d):

```
KEEP   (nothing removed):  q -> s1 .. s_t[d1 d2 d3]  -> continue -> answer     x K
DELETE (d2 removed):       q -> s1 .. s_t[d1    d3]  -> continue -> answer     x K
```

- Both arms resume from the **byte-identical prefix** at step t. The keep runs are shared by all sources of that
  step; the base run's own ending counts as keep run 1.
- **Delete arm:**
  - d's block is removed from step t's tool output, with no renumbering;
  - d is blocked from every later tool output, matched by canonical URL, S2 paper id or text hash;
  - browsing d's URL returns the tool's normal failure message.
- **Sham arm** (pilot only): runs the exact edit code path but removes nothing, as a negative control.
- At temperature 1.0 two continuations from the same prefix differ anyway. The keep arm measures that natural
  noise, and only the difference beyond it is attributed to the deletion.

### 3.2 Metrics (per site; A = keep runs, B = delete runs)

| Metric | Definition | Used as |
|---|---|---|
| **T1** Δrubric | mean coverage(A) − mean coverage(B); positive = the source helped | quality effect |
| **T2** content drift | Claims are extracted from each answer, and a claim counts as matched if some claim in the other answer entails it (DeBERTa-v3-large NLI ≥ 0.5, among the top-5 by Qwen3-Embedding similarity). Drift = 1 − F1 of matched claims. T2 = mean drift over A×B pairs − mean drift over A×A pairs (the noise floor). | content effect |
| T4 | next-query shift: 1 − cosine of the first query after step t, A×B minus A×A | recorded |
| T5 | retrieval divergence: Jaccard distance of later source sets (excluding d), A×B minus A×A | recorded |
| T7 | Δ tool calls after step t, B − A | recorded |
| T3, T6 | source-carried claims, citation accuracy | dropped in v1 (user decision); raw data kept |

- **Significance:** exact permutation tests that pool the 2K runs and enumerate all splits; for T2 the pairwise
  statistic is recomputed under each relabeling.
- **Label:** `influential = p_T1 < 0.05 OR p_T2 < 0.05`. The OR of two tests has a nominal false-positive rate of
  about 9.75%; this is the chance level used throughout.

### 3.3 Pilot (10 queries, 55 sites) and the choice of K

| Version | Influential | Sham significant (target ≤ 10%) | Cited sources influential (target ≥ 30%) |
|---|---|---|---|
| K=4 per arm | 10.9% | 1.8% (pass) | 8.1% (fail) |
| K=8 per arm | 29.1% | 10.9% (marginal) | 32.4% (pass) |
| K=6 (first 6 of the K=8 runs) | 21.8% | 5.5% (pass) | – |

- **K=4 was underpowered:** the smallest attainable p is 0.029.
- **K=8 met the signal target.** K=6 was chosen for the full run to fit the ~$150 judge budget. Its per-site metrics
  correlate 0.89–0.99 with the K=8 values.
- **Other pilot checks:**
  - Blocking: 160 block events, 0 violations.
  - Greedy replay did *not* reproduce the base tool sequence exactly: vLLM bf16 numerics flip a near-tie after
    142 identical tokens. This is documented; the keep arm absorbs it.
  - The cache-miss rate is about 97%, because continuations at T=1 almost always issue new queries.

### 3.4 Full run (2026-12-01 → 12-03)
- 290 non-pilot queries, K=6 keep + K=6 delete, no sham; site caps unchanged.
- 17,516 runs, all judged ($171 at batch price).
- **Labels:** `$P/data/labels/sites__all__rubric_v1_gemini38flash__claims_v1_gemini38flash__pairs_v1_k6__2026-12-03T080013.parquet`.
  - 2,079 sites from 297 queries; 3 queries gave no sites under the spec's skip rules.
  - All sites are valid (6 + 6 runs each).
  - Split: train 1,646 sites (237 queries), test 433 (60 queries).
  - Sites per query 7.0, edit steps per query 2.9.
- **Site mix:**

  | Grouping | Sites |
  |---|---|
  | Source type | 1,771 S2 paper snippets, 308 Google web results |
  | Pick type | cited 834, random 759, uncited 486 |
  | Step position | early 779, middle 664, late 633 |
  | Domain | 335–361 per domain |

  70% of sites ended up cited in the base answer, because random picks are often cited too.

### 3.5 Phase 1 results

| Metric | Mean | SD | Sites with p < 0.05 |
|---|---|---|---|
| T1 Δrubric | +0.005 | 0.047 | 5.1% (≈ chance) |
| T2 drift | +0.010 | 0.029 | **13.8%** |
| T4 next query | +0.004 | 0.080 | 4.8% |
| T5 retrieval | +0.005 | 0.081 | 3.7% |
| T7 tool calls | +0.038 | 0.251 | 0.7% |
| **Influential (T1 or T2)** | | | **17.5%** (chance ≈ 9.75%) |

Influential rate by group:

| Grouping | Influential |
|---|---|
| Cited in base answer / not cited | 21.4% / 8.2% |
| Pick type: cited / random / uncited | 20.0% / 20.7% / 8.0% |
| Tool: S2 snippet / Google | 19.3% / 6.8% |
| Step: early / middle / late | 19.4% / 18.1% / 14.5% |
| Domain | 14.4% (Humanities) to 19.9% (Health) |

**Key facts:**
1. **Natural variation is huge.** Two keep continuations from the same prefix share only about a quarter of their
   claims: the mean A×A drift is 0.753. Deleting a source adds 0.010 on average. Single-run comparisons of
   agent answers are therefore meaningless; the keep arm is essential.
2. **Influence is sparse:** about 8 points above chance overall. With a 9.75% false-positive rate, roughly half of
   the positive labels may be chance.
3. **Influence is about content, not quality.** T2 is the only metric clearly above chance. T1 is at chance, and
   its split-half reliability (3 vs 3 runs per arm) is r = 0.27 (0.42 projected to 6 runs).
4. **Among T2-significant sites,** T1 is positive in 54.5% (n = 286). Helpful and harmful deletions are about
   equally common.
5. **Citation is a weak proxy.** Cited sources are influential 21% of the time, so most cited sources do not
   causally matter. Uncited sources are rarely influential (8%, about chance).

---

## 4. Phase 2a: the influence explainer

### 4.1 Data and targets
- **Input:** the 2,079 phase 1 sites (`$P/data/phase2/explainer/sites.jsonl`).
- **Explainer input text** (`causaltrace/explainer/fmt.py`, shared with DPO scoring): the question, then the agent
  trajectory up to and including the tool output that contains the source (left-truncated to 8,192 tokens), then
  the source text.
- **Targets**, chosen from the phase 1 gate checks (`PHASE2.md` §2):
  - **T1** (regression, weighted by inverse sampling variance);
  - **T2** (regression);
  - **influential** (binary).

  T4/T5/T7 were dropped (at or below chance). There is no useful/harmful class, because the sign is too noisy.
- **Survey contamination proxy.** ResearchQA questions come from survey papers, and the question's own survey would
  look trivially influential. The flag is a review-like title AND source–rubric similarity at or above the 90th
  percentile (72 of 2,079 sources). Results are reported with and without flagged sources; in DPO they get reward 0.

### 4.2 Model and training
- Qwen3-4B-Base + LoRA (r = 16, all linear layers), last-token pooling, a linear head with 3 outputs.
- Loss = Huber(T1, standardized) × inverse-variance weight + Huber(T2, standardized) + BCE(influential,
  class-weighted).
- 2 epochs, LoRA lr 1e-4, head lr 1e-3, gradient accumulation 8, seed 0.
- One configuration, **no hyperparameter search**: nothing was tuned on evaluation folds. Qwen3-1.7B-Base was used
  only to debug the pipeline.

### 4.3 How the explainer is evaluated (`scripts/eval_explainer.py`)

**Protocol**
- **5-fold cross-validation grouped by source survey.** All questions from one survey sit in one fold, so every
  site is predicted by a model that never saw its survey.
- **Replication:** the original train/test split (model trained on 1,646 train sites, tested on 433 test sites from
  60 unseen queries).
- **CIs:** 95% intervals from a **query-clustered bootstrap** (2,000 resamples over 297 queries). Sites from the same
  query are correlated, so resampling sites would overstate precision.
- **Subsets:** all sites; survey-flagged sources removed; each of the 6 domains.

**Metrics**

| Target | Metric | What it answers |
|---|---|---|
| influential | **AUROC** of P(influential) | Does it rank influential sources above non-influential ones? 0.5 = chance. |
| T2 | **Spearman** ρ(pred T2, T2) | Does it order sources by how much deleting them changes the answer's content? |
| T1 | **Spearman** ρ(pred T1, T1) | Does it order sources by how much they improve rubric quality? |
| each | **explainer − baseline** difference, same bootstrap | Is it better than the cheap alternatives? |

**Baselines.** Only scores available at decision time count, because the agent picks a search action before knowing
what it will cite:
- query–source embedding similarity (Qwen3-Embedding-0.6B);
- negative retrieval rank;
- logistic/ridge regression on simple features (rank, step, tool, number of sources, log length, similarity),
  fitted on the same folds.

`cited_in_base` is shown as a **reference only**: it is not available at decision time.

**Extra analyses** (`scripts/explainer_extra.py`, out-of-fold predictions only):
- stacking explainer + features (incremental AUROC);
- partial Spearman of pred T2 given the features;
- AUROC within strata: cited / uncited, S2 / Google.

**Gate** (fixed before training): the result picks the DPO reward.
- **Influence passes** if the CI of AUROC(explainer) − AUROC(similarity) is above 0.
- **T1 passes** if the Spearman CI is above 0 and beats similarity.
- Both pass: reward = pred T1. Only influence passes: reward = pred T2. Influence fails: stop RL.

### 4.4 Results

| Target (metric) | Explainer | Similarity | Rank | Features | Cited (ref.) | Explainer − similarity |
|---|---|---|---|---|---|---|
| Influential (AUROC) | **0.676** [0.644, 0.707] | 0.545 | 0.584 | 0.658 | 0.597 | **+0.131** [0.086, 0.175] |
| T2 (Spearman) | **0.243** [0.194, 0.294] | 0.059 | 0.101 | 0.221 | 0.210 | +0.185 [0.123, 0.250] |
| T1 (Spearman) | 0.028 [−0.021, 0.079] | 0.066 | 0.014 | 0.044 | 0.010 | −0.038 [−0.097, 0.026] |

- **Robustness:**
  - Without survey-flagged sources: AUROC 0.662 vs 0.520 for similarity.
  - Original test split: AUROC 0.693 vs 0.516; T2 0.291 vs 0.029.
  - Per domain: the AUROC gain over similarity is positive in all 6, with the CI above 0 in 4 (Engineering and
    Humanities include 0).
- **Versus simple features:**
  - Stacking adds +0.016 AUROC [−0.004, 0.035], not significant.
  - The partial Spearman of pred T2 given the features is 0.116 [0.064, 0.168], so the explainer carries some
    unique T2 information.
- **Where the signal lives:**
  - Among cited sources: AUROC 0.667 vs 0.561 for similarity.
  - Among uncited sources: everything is at chance (explainer 0.484).
  - Google steps: at chance (0.519, n = 308). The signal is in S2 steps (0.663).
- **Gate outcome** (2026-12-04 16:20 UTC): influence passes, T1 fails, so **the DPO reward is predicted T2**.

**Reading.** Influence is partly predictable at decision time, which beats a plain relevance signal. Most of the
predictable part is structural (rank, position, tool) and is captured by a small feature model. Quality impact
(T1) is not predictable, consistent with its low reliability.

---

## 5. Phase 2b: step-level DPO on DR Tulu

### 5.1 Data
- **States:** the exact prompt right before DR Tulu generated a search call.
  - 2,500 states from 1,228 queries: 714 from train-split deletion questions, 1,786 from the 988 DPO-state questions.
  - At most 3 states per query; prompts up to 12k tokens.
- **Candidates:** 6 next actions per state (15,000), sampled with DR Tulu's own single-step generator (same stop
  sequences, temperature 1.0) and executed through the same cached tool wrapper.
  - 97.3% are search actions; non-search actions and tool errors are excluded from pairs.
- **Action value:** V(a) = Σ R(d) over the candidate's *eligible* sources (new to the prefix, not survey-flagged).
  R is one of:
  - predicted T2 (the explainer, retrained on all sites);
  - similarity (the baseline reward);
  - random (control).
- **Pairs:**
  - Candidates are grouped by **tool and number of eligible sources** (count matching). Within the group with the
    largest gap: chosen = argmax V, rejected = argmin V.
  - The top third of states by gap is kept, giving about 808 pairs per set (728 train / 80 validation).
  - Count matching was decided before any training. Without it, the similarity reward picked the action with
    *more* sources in 98.6% of pairs, so it would have been a "return more results" reward.
- **Agreement between rewards:** on 359 shared states, pred_T2 and similarity choose the same action 102 times and
  opposite actions 70 times.

### 5.2 Training
- LoRA r = 16 on DR-Tulu-8B, β = 0.1, lr 2e-5, 2 epochs (91 optimizer steps), gradient accumulation 16.
- Loss on action tokens only; reference = the adapter disabled.
- The merged weights keep DR Tulu's generation config, so decoding is unchanged.
- Three models: pred_T2, similarity, random.

### 5.3 How DPO is evaluated
- **Training-time check:** pair accuracy on held-out validation pairs (80 per set, ±0.11 noise), i.e. whether the
  learned preference generalizes to new states.
- **Behavioural check:** the test_mini evaluation (section 8) against released DR Tulu, with two controls:
  - **similarity DPO:** does the explainer beat a plain relevance reward?
  - **random-pairs DPO:** same states and pairs as pred_T2 but random orientation; does any small DPO perturbation
    give the same shift?

### 5.4 Results
- Training accuracy reaches 0.9–1.0 in epoch 2 for all three models. The policies do move.
- Final validation pair accuracy:

  | Model | Val accuracy |
  |---|---|
  | pred_T2 | 0.51 |
  | similarity | 0.55 |
  | random | 0.59 |

  All three are within noise of chance (figure `docs/figures/dpo_val_acc.png`).
- Preferences learned from about 730 pairs do not generalize to new states, so a stronger run would only memorize
  harder. **This triggered a redesign** (2026-12-05 06:30 UTC, before any DPO test result): the oracle check (section
  6) became the main RL-side experiment, and the test_mini evaluation of the DPO models went ahead regardless.

---

## 6. Phase 2c: the oracle check

**Question.** Set DPO's learning problem aside and ask directly: when the agent takes the action that a score
ranks highest, does the final answer actually get better?

### 6.1 Design
Fixed before any rollout (`PHASE2.md` §4b).
- **States:** 200 states from the DPO-state questions, which the explainer never saw.
- **Candidates:** per state, 3–4 candidate search actions from one count-matched group (same tool, same number of
  eligible sources, different results). 707 candidates in total.
- **Continuations:** for each candidate, 2 continuations of released DR Tulu from prefix + action + its tool
  output, giving 1,414 runs.
  - 1,385 are ok. 29 failed when the Serper credits ran out; they are reported as missing.
  - A scan confirmed that no accepted run contains a tool error (`scripts/tool_error_scan.py`).
- **Outcomes per candidate** (mean over its continuations):
  - rubric coverage (same judge);
  - the fraction of the candidate's sources cited in the final answer;
  - answer words;
  - tool calls.
- **Scorers** (all decision-time):
  - V_pred_T2 (the DPO reward);
  - V_pred_T1;
  - V_similarity;
  - V_features (the ridge regression from §4, summed);
  - random.
- **Statistic:** within each state, the Spearman correlation between scorer and outcome across candidates,
  averaged over states. 95% CIs from a state-clustered bootstrap. The primary contrast is pred_T2 − similarity.
- **Ceiling:** each candidate's two continuations measure outcome reliability, which caps the correlation a
  perfect scorer could show.

### 6.2 Results (`docs/figures/oracle_scores.png`)

| Score | Final rubric (184 states) | Share of the candidate's sources cited (171 states) |
|---|---|---|
| pred_T2 (DPO reward) | +0.017 [−0.075, +0.107] | **+0.238 [+0.144, +0.329]** |
| pred_T1 | +0.041 [−0.054, +0.134] | +0.053 [−0.037, +0.145] |
| similarity | +0.040 [−0.055, +0.131] | +0.038 [−0.059, +0.139] |
| features ridge | +0.043 [−0.054, +0.135] | **+0.334 [+0.239, +0.424]** |
| random | −0.013 [−0.102, +0.084] | −0.019 [−0.113, +0.072] |

- pred_T2 − similarity: rubric −0.023 [−0.149, +0.103]; cited share +0.199 [+0.075, +0.320].
- **Ceiling:** the two continuations of a candidate correlate r = 0.24 within state. About a quarter of the
  within-state rubric variance comes from the action, and a perfect scorer could show about 0.62. Every score is
  far below that.
- **Descriptive:** rubric vs cited share +0.03; rubric vs answer length +0.17.
- An early look at 54 states had pred_T1 at +0.18 on rubric. On the full 184 states it is +0.04, and only full-set
  numbers are reported.

**Reading.** The explainer predicts what the agent will *use* (cite), not what improves the answer, and in this
agent the two are unrelated. The choice of action does matter a little for quality, but no cheap decision-time
score sees it. This explains the weak DPO result.

---

## 7. Phase 2d: test_mini evaluation, design

- **Data:** ResearchQA test_mini, 776 questions, never used before (0 overlap with our 300 or the DPO questions).
  It includes 50 Business & Economics questions, a domain the explainer never saw.
- **Systems:**
  - released DR Tulu;
  - DPO pred_T2;
  - DPO similarity;
  - DPO random.

  All use the same agent, services, tools, cache and decoding; only the search-agent weights change, served under
  the same model name. One run per question per system.
- **Metrics:**
  - rubric coverage (same judge);
  - citation grounding with local NLI (DeBERTa-v3-large, phase 1 threshold):
    - *cite support rate*: cited statements entailed by their cited snippets;
    - *grounded sentence rate*: answer sentences with at least one supported citation;
  - behaviour: tool calls by type, answer words, distinct citations. Rubric coverage rewards length, so length is
    tracked.
- **Statistics:** paired bootstrap over questions; per-domain breakdown (exploratory: 7 domains, no multiplicity
  correction); B&E reported separately.

## 8. Phase 2d: results (final, 2026-12-05 21:35 UTC)

All 4 × 776 runs are ok, with 0 tool errors. Figure: `docs/figures/testmini_rubric.png`. Full tables:
`docs/PHASE2_RESULTS.md` E and E2.

**Rubric coverage** (paired over 776 questions, 95% CI):

| System | Rubric | vs released | vs DPO random |
|---|---|---|---|
| Released DR Tulu | 0.7743 | – | – |
| DPO random pairs (control) | 0.7785 | +0.0041 [−0.0040, +0.0122] | – |
| DPO similarity | 0.7774 | +0.0031 [−0.0056, +0.0117] | −0.0010 [−0.0096, +0.0073] |
| DPO pred_T2 (explainer) | 0.7823 | +0.0080 [−0.0012, +0.0168] | +0.0038 [−0.0051, +0.0129] |

- pred_T2 vs similarity, direct: +0.0049 [−0.0041, +0.0135].
- Business & Economics (unseen domain): all three DPO models within noise of released (−0.016 to −0.001).
- Per domain: each real-reward system has one domain with a CI above 0, and it is a different domain each time
  (pred_T2 Humanities, similarity Life & Earth). That is consistent with chance over 21 tests.

**Grounding and behaviour:**

| Metric | Released | Random | Similarity | pred_T2 |
|---|---|---|---|---|
| Cited statements supported (NLI) | 0.698 | 0.693 | 0.697 | 0.696 |
| Sentences with a supported citation | 0.539 | 0.540 | 0.543 | 0.535 |
| Tool calls / question | 3.20 | 3.20 | 3.25 | 3.27 |
| Google searches / question | 0.56 | 0.56 | 0.66 | 0.66 |
| Answer words | 2,027 | 2,028 | 2,034 | 2,002 |

**Reading:**
1. No DPO model significantly improves answer quality.
2. The explainer reward is not significantly better than either control.
3. Random-pairs DPO changes nothing measurable. Both real rewards make the agent use Google search about 0.1 times
   more per question (vs random: pred_T2 +0.097 [+0.006, +0.184], similarity +0.101 [+0.012, +0.192]). The
   preferences did transfer into behaviour, just not into rubric gains.
4. This is what the oracle check predicts: the reward ranks actions by what will be cited, which is unrelated to
   answer quality.

---

## 9. How each phase was evaluated (validity checklist)

| Phase | Safeguards in place | Known limitations |
|---|---|---|
| 1. Deletion | <ul><li>Byte-identical prefixes; a keep arm as the noise floor at every step.</li><li>Exact permutation tests; sham control in the pilot; blocking check (0 violations).</li><li>K chosen from the pilot (power vs budget); split-half reliability of T1 measured.</li><li>Chance rate stated next to every rate.</li></ul> | <ul><li>The sham was measured only in the pilot (55 sites); at K=8 it was 10.9% vs the 10% target. At K=6 on the pilot it was 5.5%.</li><li>About half the positive labels may be chance (17.5% vs 9.75%), so the labels are noisy.</li><li>T1 is unreliable at K=6.</li><li>Greedy replay was not exact (bf16 numerics).</li><li>The judge is an LLM swap (gemini-3.8-flash for gpt-4.1-mini). It was checked batch vs online, but not against human ratings.</li></ul> |
| 2a. Explainer | <ul><li>CV grouped by source survey, plus the untouched original test split.</li><li>Query-clustered bootstrap CIs; decision-time baselines, including a feature model.</li><li>Contamination proxy, with results with and without it.</li><li>Gate criteria fixed before training; no hyperparameter search.</li></ul> | <ul><li>The survey proxy is heuristic (the exact survey can't be matched).</li><li>The gain over the feature model is small.</li><li>The labels are noisy (above), which caps the attainable AUROC.</li></ul> |
| 2b. DPO | <ul><li>Count matching decided before training; held-out validation pairs.</li><li>Similarity and random-pairs controls trained identically; decoding unchanged.</li></ul> | <ul><li>Small pair sets (about 730 train pairs).</li><li>80 validation pairs (±0.11).</li><li>One seed per model.</li></ul> |
| 2c. Oracle | <ul><li>Analysis fixed before rollouts; candidates count-matched; random scorer as a floor.</li><li>Outcome reliability measured (ceiling).</li><li>Tool-error scan; only full-set numbers reported.</li></ul> | <ul><li>2 continuations per candidate (reliability 0.39 for the mean).</li><li>29 of 1,414 runs missing.</li></ul> |
| 2d. test_mini | <ul><li>Untouched split; paired bootstrap; unseen-domain subset.</li><li>Grounding and behaviour checks (length).</li><li>Same environment for all systems: the evals were paused rather than run without Google search during the Serper outage.</li></ul> | <ul><li>One run per question per system (sampling noise is in the CI, but there are no repeated seeds).</li><li>Per-domain tests are exploratory.</li><li>The judge rewards length.</li></ul> |

---

## 10. Deviations from the plan and incidents

| When (UTC) | What | Effect |
|---|---|---|
| 11-30 | Judge gpt-4.1-mini → gemini-3.8-flash (model only) | Everything is scored by one judge |
| 11-30 | Metrics T3/T6 dropped; Business & Economics dropped | 6 domains × 50 questions |
| 12-01 | K=4 → K=8 (pilot) → K=6 (full run) | Power vs the $150 budget |
| 12-01/02 | MCP diskcache on NFS corrupted, so all tool calls failed for about 11 h | No bad data: errors are never cached and runs were retried. Fix: node-local cache |
| 12-04 | Count-matched DPO pairs | Prevents a "more results" reward |
| 12-05 06:30 | Oracle check promoted to the main RL experiment after DPO validation stayed at chance | Section 6 |
| 12-05 | Random-pairs eval added after the borderline pred_T2 result | Control for any DPO perturbation |
| 12-05 12:10 | Serper credits exhausted | Oracle missing 29 runs; evals paused until a new key arrived (16:50) |
| 12-05 17:15–18:55 | Damaged NFS blocks in 3 Qwen3-8B (browse model) shards. Jobs failed to start everywhere except t9-24, which had the files in page cache. | Shards rewritten from t9-24's cache and SHA-256 verified from another node; 4 jobs delayed about 1.5 h; no data affected |

---

## 11. Budget and compute

| Item | Spend |
|---|---|
| Phase 1 judge (batch, about 190M tokens) | ≈ $171 |
| Phase 2 judge, batch (released + pred_T2 test_mini, oracle part 1) | $12.78 of the $13 cap |
| Phase 2 judge, Vertex (oracle part 2, similarity + random test_mini) | $16.82 of the $23 cap |
| Explainer, DPO, grounding | local GPUs, no API cost |

---

## 12. Where everything is

All paths are relative to the project root `$P` on the cluster (`$P/causaltrace` = this repo, `$P/data` = all experiment data; on Babel `$P = $D/projects/anlp`, where `$D` is the user's data directory).

| Artifact | Path |
|---|---|
| Phase 1 runs (every attempt), sites, prefixes | `data/runs/<qid>/` |
| Phase 1 judge outputs | `data/scores/{rubric,claims,pairs}/` |
| Phase 1 labels | `data/labels/sites__all__…_pairs_v1_k6__2026-12-03T080013.parquet` |
| Explainer data / runs / eval | `data/phase2/explainer/{sites.jsonl, runs/, eval__Qwen3-4B-Base.*}` |
| DPO states, candidates, pairs, models | `data/phase2/dpo/` |
| Oracle rollouts and analysis | `data/phase2/oracle/` |
| test_mini runs, rubric, grounding, comparisons | `data/phase2/eval/<system>/`, `data/phase2/eval/compare__*` |
| Judge spend ledger | `data/phase2/judge_ledger.json` |
| Local copies of the result summaries | `results/phase2/` (this repo) |
| Manifests and code snapshots | `data/manifests/`, `data/code_snapshots/` |


### Inventory check (2026-12-05 23:11 UTC, `scripts/export_figure_data.py`, saved as `results/inventory.json`)

| Collection | Runs (final status) | Attempt files kept | Judged | Size |
|---|---|---|---|---|
| Phase 1 deletion runs (300 queries: pilot + full) | 18,590 ok | 19,566 | rubric 18,690 ok; claims 18,683 ok + 7 parse failures | 2.65 GB |
| test_mini, released DR Tulu | 776 ok | 811 | rubric 776, grounding 776 | 0.21 GB |
| test_mini, DPO pred_T2 / similarity / random | 776 ok each | 796 / 791 / 806 | rubric 776, grounding 776 each | 0.21 GB each |
| DPO decision-state base runs | 988 ok | 1,032 | – | 0.27 GB |
| Oracle continuations | 1,385 ok, 29 failed (Serper outage) | 1,720 | rubric 1,385 | 0.22 GB |
| DPO candidates / scores | 2,500 states × 6 candidates | – | 2,500 score files | – |

- Every run index points to an existing trajectory file: 0 missing.
- Kept on disk:
  - all retry attempts;
  - 55,594 tool-cache entries;
  - 67 manifests;
  - 19 code snapshots;
  - all phase 1 label versions (pilot K=4/6/8, full K=6);
  - the explainer runs (5 folds, test split, final model);
  - the DPO models (LoRA + merged).
- The 7 claim-extraction parse failures are the only gaps in the judge outputs. They affect T2 pairs for those runs only, and the labels use the pairs available (`T2_n_used`).
- Figure tables (no text): `results/phase2/figdata/`. Candidate paper figures: `docs/figures/paper/` (catalog in its `README.md`).

### Local backup (2026-12-05)
- An off-cluster archive of the full `data/` directory is kept by the authors (available on request):
  - file: `causaltrace_data_20261205.tar.zst`;
  - size: 1.47 GB compressed; 10.1 GB, 150,658 files uncompressed.
- What it includes: all runs and attempts, scores, judge batches, labels, tool cache, manifests, code snapshots and logs, plus all of phase 2 except `phase2/dpo/models`.
- What it leaves out:
  - the DPO models, deliberately; they can be rebuilt from the training config and pairs;
  - `locks/`.
- Checks:
  - tar reported no read errors (so no damaged NFS blocks in `data/`);
  - sha256 matches the node copy (`.sha256` file next to it);
  - the archive decompresses cleanly;
  - the file list is in `contents.txt`.
- Restore: `zstd -dc causaltrace_data_20261205.tar.zst | tar -xf -` gives `data/`.
- The Babel allocation `ct_dev` (11384945) was released after the copy.
