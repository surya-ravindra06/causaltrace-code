# CausalTrace phase 2: source-influence explainer and step-level DPO

Status: **complete** (2026-12-04 → 2026-12-05 21:35 UTC). Authors: Ravindra Telidevara, Janmay Panchal (runs executed with Claude Code as the coding agent).
Results are filled in [`PHASE2_RESULTS.md`](PHASE2_RESULTS.md) as they arrive; the run log is in
[`PHASE2_RUNBOOK.md`](PHASE2_RUNBOOK.md).

## 1. Goal

The deletion experiment (phase 1) measured, for 2,079 retrieved sources in DR-Tulu-8B trajectories on ResearchQA,
how much each source causally changes the final answer (T1 rubric coverage, T2 claim drift, T4, T5, T7; K=6
keep and K=6 delete continuations per site). Phase 2 asks:

1. **Is causal influence predictable** from what the agent has seen so far (question + trajectory prefix + the
   source), without re-running anything? We train an explainer on the phase 1 labels.
2. **Is the explainer a useful reward for search decisions?** We use it to score candidate next search actions and
   train DR Tulu with step-level DPO, then evaluate on the untouched ResearchQA test_mini split.

The paper's core claims do not depend on question 2. The headline results are the measurement (only a small
fraction of sources truly move answers, and citation is a weak proxy for that) and whether influence is
predictable. RL is a bonus.

## 2. What the phase 1 labels allow (gate checks, 2026-12-03)

| Check | Result | Consequence |
|---|---|---|
| Sites with a significant T1 (p<0.05) | 5.1% | Single-site T1 tests have little power at K=6 |
| T1 split-half reliability (3 vs 3 runs per arm) | r=0.27; 0.42 projected to 6 runs | T1 carries real but noisy signal, sign included. Usable as a regression target, not as hard labels |
| T1 sign among T2-significant sites | 54.5% positive (n=286) | Helpful and harmful sources are about equally common |
| Sites with a significant T2 | 13.8% | The one metric clearly above chance |
| Sites with significant T4 / T5 / T7 | 4.8% / 3.7% / 0.7% | At or below chance: dropped as targets |
| Influential (T1 or T2 significant) | 17.5% (chance about 9.75%) | Roughly half of the positive labels may be chance |
| Influential: cited / random / uncited picks | 20% / 21% / 8% | Signal lives in sources the agent uses |
| Decision-time baselines, test AUROC for influential | cited-in-answer 0.62 (reference only), retrieval rank 0.60 | The bar for the explainer |

Decisions that follow (reviewed with a second opinion on 2026-12-04):
- No useful/harmful 3-class label (57 such test sites; the sign is too noisy at the site level).
- Targets: **T1** (regression, weighted by each site's sampling variance), **T2** (regression), **influential**
  (binary). T4, T5 and T7 are dropped.
- Only decision-time baselines count. Whether a source will be cited is not known when the agent picks its next search.

## 3. Explainer

- **Model:** Qwen3-4B-Base + LoRA (r=16, all linear layers), last-token pooling, a linear head with 3 outputs. A
  Qwen3-1.7B-Base run is used only to debug the pipeline.
- **Input** (`causaltrace/explainer/fmt.py`, shared with DPO scoring): question, then the agent trajectory up to and
  including the tool output that contains the source (left-truncated to fit 8,192 tokens), then the source.
- **Loss:** Huber(T1, standardized) × inverse-variance weight + Huber(T2, standardized) + BCE(influential, class-weighted).
- **Evaluation** (`scripts/eval_explainer.py`):
  - 5-fold cross-validation grouped by source survey, over all 2,079 sites, plus the original train/test split.
  - Cluster-bootstrap 95% CIs over queries.
  - Subsets: all sites, survey-flagged sources removed, per domain.
- **Baselines:** query–source embedding similarity (Qwen3-Embedding-0.6B), retrieval rank, a logistic/ridge model on
  simple features (rank, step, tool, number of sources, length, similarity). `cited_in_base` is a reference only.
- **Survey contamination proxy:** ResearchQA questions are generated from survey papers, and the question's own
  survey would look extremely influential. `source_survey` is an internal ResearchQA id (not a Semantic Scholar id),
  so the survey can't be matched exactly. Proxy flag: review-like title AND source–rubric similarity at or above the
  90th percentile over all sites. Flagged sources get reward 0 in DPO, and explainer results are also reported
  without them.

### Gate (about hour 12)
- **Influence passes** if AUROC(explainer) − AUROC(similarity) for influential has a 95% CI above 0 (CV, all sites).
- **T1 passes** if Spearman(pred T1, T1) has a CI above 0 and beats similarity.
- **Decision:**
  - Both pass: reward = predicted T1 (directional).
  - Only influence passes: reward = predicted T2 (continuous influence).
  - Influence fails: **stop RL.** The paper becomes the measurement and predictability result.
- **Outcome (2026-12-04 16:20 UTC):** influence passes (AUROC diff +0.131, CI [0.086, 0.175]); T1 fails (Spearman
  0.028, CI includes 0). **Reward = predicted T2.** Numbers: `docs/PHASE2_RESULTS.md` sections B–C.

## 4. Step-level DPO

- **States** (`scripts/dpo_sample.py --make-states`): the exact prompt string right before DR Tulu generated a
  search call. Sources are the ok base runs of the 237 train-split deletion queries plus 988 new ResearchQA questions
  (`data/phase2/queries_dpo_states.jsonl`: full minus test_mini, test, valid and our 300; balanced over 6 domains).
  Up to 3 states per query, prompt ≤ 12k tokens, at most 2,500 states.
- **Candidates** (`--sample`): 6 next actions per state, generated by DR Tulu's own single-step generator
  (`client._generate_single_response_vllm`: same stop sequences, temperature 1.0, dynamic max tokens as the agent
  loop). The tool call is detected with `client._find_first_tool_call` and executed through the same cached,
  rate-limited tool wrapper as every run. Non-search actions are kept in the data but excluded from pairs.
- **Scoring** (`scripts/dpo_score_pairs.py`):
  - V(a) = Σ R(d) over the candidate's **eligible** sources: new to the prefix and not survey-flagged.
  - R = predicted T1 or predicted T2 (final explainer trained on all sites), or similarity for the baseline reward.
- **Pairs:**
  - Candidates are grouped by **tool and number of eligible sources** (count matching). In the state's group with
    the largest gap: chosen = argmax V, rejected = argmin V (distinct responses).
  - Keep the top third of states by gap.
  - Pair sets: gate reward, similarity, and random (same states and groups as the gate reward, random orientation).
  - **Why count matching (decided 2026-12-04 18:05 UTC, before any training):** V is a sum, so without it a pair
    mostly rewards returning *more* sources. On the first ~220 scored states the chosen action had more eligible
    sources in 98.6% of similarity pairs (4.8 vs 1.6 on average) and 66% of predicted-T2 pairs. The similarity
    control would then be a "more results" reward, and the comparison would not isolate which sources an action
    finds. With matching, V differs only by which sources come back; about 96% of states still have a valid pair.
    The unmatched version stays available (`--no-match-count`).
- **Training** (`scripts/train_dpo.py`):
  - LoRA r=16 on DR-Tulu-8B, β=0.1, lr 2e-5, 2 epochs, 10% validation pairs.
  - Loss on action tokens only; no EOS appended; reference = adapter disabled.
  - Merged weights keep DR Tulu's generation_config (decoding unchanged).

### 4b. Redesign after DPO training (decided 2026-12-05 06:30 UTC, before any DPO test result or oracle rollout)

What we saw: DPO moved the policy (training accuracy 0.9-1.0 in epoch 2, margin ~0.2-0.3) but validation accuracy on
held-out pairs stayed at chance for the explainer reward (final 0.51; random pairs 0.59; 80 pairs, about +-0.11).
The preferences do not generalize from 728 pairs. A stronger run would only memorize harder, so it was dropped.

Changes:
1. **The oracle check becomes the main RL-side experiment** (it was a stretch item). It asks the question DPO
   could not answer cleanly: when the agent takes a high-V action, does the final answer actually get better or use
   those sources? This holds regardless of whether a policy can learn V. Design (`scripts/oracle_rollouts.py`):
   - 200 states from the DPO-state questions only (the explainer never saw them); per state, up to 4 candidates
     sampled at random from one count-matched group (same tool and number of eligible sources, distinct result
     sets); 2 continuations per candidate from state + action + tool output (1,414 runs, same harness).
   - Outcomes: rubric coverage (same judge, batch), whether the final answer cites the candidate's sources,
     answer length, tool calls.
   - Analysis (fixed now): within-state association between each scorer and the outcome, on the same rollouts.
     Scorers: V_pred_T2 (the reward), V_similarity, V_pred_T1, and random. Primary statistic: the mean
     within-state Spearman between scorer and mean rubric coverage per candidate; state-clustered bootstrap CI;
     the difference pred_T2 - similarity. Secondary: the same for "fraction of the candidate's eligible sources
     cited in the final answer" (realized influence).
2. **DPO test_mini evaluation still runs** for pred_T2 (started 05:38) and similarity (after its training), so the
   DPO result is reported either way. The random-pairs model is evaluated only if a DPO model beats released DR Tulu.
3. **Explainer claims are reported against simple features** (`docs/PHASE2_RESULTS.md` B2): the explainer adds
   little over a feature regression for the binary label but carries unique T2 information.

Later additions (2026-12-05, after the pred_T2 test result, still before the oracle results):
- The random-pairs model is evaluated after all: the pred_T2 gain was borderline (+0.008, CI [-0.001, +0.017]), and
  random pairs tell whether any small DPO perturbation gives the same shift.
- A "features ridge" scorer (simple decision-time features -> T2, summed over the candidate's eligible sources) was
  added to the oracle scorers, so the explainer is compared with the same baseline as in B2.

Outcome (12:45 UTC, `docs/PHASE2_RESULTS.md` G): no decision-time score, including the DPO reward, ranks candidate
actions by final-answer rubric (all within +-0.05 of 0, CIs include 0), although ~24% of within-state rubric variance
comes from the action. pred_T2 does rank them by how much of their content gets cited downstream (+0.24 vs +0.04
for similarity), and citation itself is unrelated to the rubric. This is the explanation of the DPO result.

### 4c. Serper outage (2026-12-05 12:10 UTC)
All Serper keys ran out of credits. Consequences and decisions:
- Oracle: complete as collected (1,385/1,414 continuations; the harness never accepts a run with a failed tool call,
  so the 29 missing ones are the only effect).
- The random-pairs and similarity test_mini evals wait for new Serper credits (~1,000 needed). They are **not** run
  without Google search: released DR Tulu and pred_T2 were evaluated with it, and DR Tulu makes ~0.6 Google searches
  per question, so a search-less run would change the environment, not just the model. Vertex budget (~$20 left)
  is held for these two evals.
- Work that needs no web search continues: citation grounding (local NLI) for released DR Tulu and pred_T2, which
  is also the metric closest to what the oracle says the reward actually targets.
- Resolved 16:50 UTC: the user provided a new Serper key (2,500 credits). Similarity and random evals ran
  17:00-21:15 UTC with 0 tool errors (936 credits for both; 1,563 left).

## 5. Evaluation

- **Data:** ResearchQA test_mini, 776 questions, never used before (0 overlap with our 300).
- **Systems:**
  - released DR Tulu;
  - DPO with the explainer reward;
  - DPO with the similarity reward;
  - DPO with random pairs (added after the borderline pred_T2 result; see 4b).
  - All four were evaluated with Google search available. Similarity and random ran after a new Serper key came
    in at 16:50 UTC; final 21:35 UTC (`PHASE2_RESULTS.md` E2).
- **Runs:** `slurm/eval_gen.sbatch` uses the same agent, services, tool cache and decoding as phase 1. Only the
  search-agent weights change, served under the same model name.
- **Metrics:**
  - rubric coverage (gemini-3.8-flash, the phase 1 rubric judge, unchanged);
  - citation grounding (local NLI, DeBERTa-v3-large-mnli: share of answer sentences whose cited snippets entail them);
  - tool calls per question and answer length (rubric coverage rewards length).
- **Statistics:** paired bootstrap over questions; per-domain results, with the 50 Business & Economics questions
  (a domain the explainer never saw) reported separately.
- **Oracle check:** promoted to the main RL-side experiment; see section 4b.

## 6. Budget and resources

- **Gemini:** $41 total ($15 on the AI Studio key, batch mode, about $0.005 per rubric judgment; $26 on Vertex,
  online, about $0.010 per judgment). Measured from phase 1 score files.
  - Plan: test_mini × 3 systems on batch ($11.6).
  - Then one result-dependent item on Vertex (random-pairs control if DPO helps, oracle check if not, about $8).
  - Hard spending caps in the judge: $13 and $23.
  - Explainer, candidate scoring, DPO and grounding use no Gemini.
- **Semantic Scholar:** key limit 1 req/s (no bursts, observed in the pilot). Phase 2 runs at 0.85 req/s
  (`CT_S2_RATE`), split across concurrent jobs (`CT_RATE_JOBS`). This is the critical path.
- **Serper:** the current key until it runs out, then the backup key (both only in mode-600 files under
  `$D/secrets/`, never printed).
- **GPUs:** dei-group A6000s and preempt (any 48/80/96 GB). Sibling copies of each job (dei + preempt) cancel each
  other on start.

## 7. Data layout (Babel, `$P/data`)

```
phase2/queries_test_mini.jsonl, queries_dpo_states.jsonl
phase2/eval/<system>/runs/<qid>/...          base-only runs (same layout as phase 1 runs/)
phase2/dpo_states/runs/<qid>/...             base runs for DPO decision states
phase2/explainer/sites.jsonl, meta.json      explainer dataset (inputs, targets, features, folds, survey flag)
phase2/explainer/runs/<model>__<holdout>/    config, train_log, preds (+ model/ for holdout none)
phase2/explainer/eval__<model>.{json,md}     metrics + gate decision
phase2/dpo/states.jsonl, candidates/<state>.json, scores.jsonl, pairs_*.jsonl, pairs_meta.json
phase2/dpo/models/<pairs>/{lora,merged,train_log.jsonl,config.json}
logs/phase2/                                 environment build, exports, ad-hoc steps
```

## 8. What did not change from phase 1

The agent workflow, decoding, tool backends, tool cache, judge model and prompts, and the phase 1 labels. Phase 2
code paths are opt-in (`CT_RUNS_DIR`, `--queries-file --base-only`, `CT_S2_RATE`), and the phase 1 defaults are unchanged.
