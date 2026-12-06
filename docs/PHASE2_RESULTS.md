# Phase 2 results

Figures (`scripts/make_figures.py`, from the summaries in `results/phase2/`): `docs/figures/oracle_scores.png` (G),
`docs/figures/testmini_rubric.png` (E), `docs/figures/dpo_val_acc.png` (D).

Filled in as runs finish. Every number links to the file it came from (Babel, `$P/data/...`).

## A. Phase 1 measurement (final, 2026-12-03)
- 2,079 sites from 297 queries (train 1,646 / test 433), K=6 keep + K=6 delete continuations per site, all valid.
- 17,516 generation runs, all judged (gemini-3.8-flash, batch). Spend ≈ $171.
- Influential (T1 or T2 significant at 0.05): 17.5% (chance ≈ 9.75%). T2 significant: 13.8%. T1 significant: 5.1%.
- Influential by pick type: cited 20.0%, random 20.7%, uncited 8.0%.
- T1 split-half reliability 0.27 (0.42 projected to 6 runs).
- Source: `labels/sites__all__rubric_v1_gemini38flash__claims_v1_gemini38flash__pairs_v1_k6__2026-12-03T080013.parquet`.

## B. Explainer (final CV, 2026-12-04 16:20 UTC)
Qwen3-4B-Base + LoRA r=16, 2 epochs; 5-fold CV grouped by source survey (all 2,079 sites predicted out of fold).
95% CIs from a query-clustered bootstrap (B=2,000, 297 queries). Full tables, including per domain:
`data/phase2/explainer/eval__Qwen3-4B-Base.{md,json}`.

| Target (metric) | Explainer | Similarity | Rank | Feature regression | Cited (ref.) | Explainer − similarity |
|---|---|---|---|---|---|---|
| Influential (AUROC) | **0.676** [0.644, 0.707] | 0.545 | 0.584 | 0.658 | 0.597 | **+0.131** [0.086, 0.175] |
| T2 (Spearman) | **0.243** [0.194, 0.294] | 0.059 | 0.101 | 0.221 | 0.210 | +0.185 [0.123, 0.250] |
| T1 (Spearman) | 0.028 [−0.021, 0.079] | 0.066 | 0.014 | 0.044 | 0.010 | −0.038 [−0.097, 0.026] |

- Without the 72 survey-flagged sources: AUROC 0.662 vs similarity 0.520 (+0.142 [0.096, 0.189]); T2 0.231 vs 0.037.
- Original test split (model trained on the train split only, 433 sites / 60 queries): AUROC 0.693 vs similarity
  0.516, rank 0.604, cited 0.616; T2 0.291 vs similarity 0.029.
- Per domain (AUROC, explainer − similarity): positive point estimate in all 6. The CI excludes 0 in 4 of them;
  Engineering (+0.05) and Humanities (+0.10) include 0.
- Caveats for the paper: (1) the explainer is only modestly better than a logistic regression on cheap features
  (rank, step, tool, number of sources, log length, similarity): 0.676 vs 0.658 AUROC, 0.243 vs 0.221 T2. Most of the
  predictable signal is structural. (2) T1 (the size of the quality change) is not predictable by any scorer.
  That fits its low reliability (split-half 0.27): T1 at K=6 is mostly noise.
- Preliminary 2-fold read (13:05 UTC), superseded: fold 2 / fold 4 AUROC 0.696 / 0.632.

### B2. Extra explainer analyses (2026-12-05 06:45 UTC, `scripts/explainer_extra.py`, out-of-fold predictions only)

| Analysis | Estimate | 95% CI |
|---|---|---|
| Influential AUROC: features logreg | 0.658 | [0.626, 0.690] |
| Influential AUROC: features + explainer logit (stacked, same folds) | 0.673 | [0.640, 0.706] |
| Gain of features + explainer over features | +0.016 | [-0.004, 0.035] |
| T2 Spearman: features ridge / features + explainer | 0.221 / 0.233 | gain +0.012 [-0.013, 0.038] |
| Partial Spearman(pred T2, T2 given features) | 0.116 | [0.064, 0.168] |
| AUROC among sources cited in the base answer (n=1,455): explainer / similarity / features | 0.667 / 0.561 / 0.636 | explainer - similarity +0.105 [0.059, 0.151] |
| AUROC among uncited sources (n=624, base rate 8%): explainer / similarity / features | 0.484 / 0.459 / 0.527 | all at chance |
| AUROC on google_search steps (n=308): explainer / similarity | 0.519 / 0.533 | at chance |

Reading:
- Most of what is predictable about influence is captured by simple decision-time features (retrieval rank, step,
  tool, number of sources, length, similarity). The explainer's gain over them is small and not significant for
  the binary label, but it carries unique information about T2 (claim drift) beyond the features.
- The explainer's signal lives in sources the agent goes on to use (cited) and in S2 snippet steps. Among sources
  that end up uncited, nothing (including the explainer) predicts influence. Since citation is not known at
  decision time, this caps how well any decision-time scorer can rank actions.

## C. Gate decision (2026-12-04 16:20 UTC)
**RL continues; the DPO reward is predicted T2** (`gate`: pass_influence = True, pass_T1 = False).
- Influence criterion: explainer − similarity AUROC CI lower bound 0.086 > 0 → pass.
- T1 criterion: explainer T1 Spearman CI includes 0 (and is below similarity) → fail, so pred_T2 is used, not pred_T1.
- Ran at hour ~5.5 of the 48–60 h window (planned ~hour 12): folds 2 and 4 got 80 GB GPUs.

## D. DPO data and training (training started 2026-12-05 01:00 UTC)
- States: 2,500 from 1,228 queries (714 from train-split deletion queries, 1,786 from the DPO-state questions).
- Candidates: 15,000 (6 per state). 97.3% search actions, 1.8% no tool call, 0.4% non-search tool, 0.6% tool errors
  (excluded). Of the returned sources, 85.9% are new to the prefix; 3.9% are survey-flagged (reward 0).
- Pairing check on partial data (first ~220 scored states, 18:00 UTC), before count matching: the chosen action had
  more eligible sources in 98.6% of similarity pairs, 66% of predicted-T2 pairs and 23% of predicted-T1 pairs.
  Reason for count matching (see PHASE2.md section 4).
- Final pair sets (count matched, top third by gap):

| Set | States with a pair | Kept (train / val) | Chosen longer (chars) | Tools (snippet / google) |
|---|---|---|---|---|
| pred_T2 (explainer) | 2,424 | 808 (728 / 80) | 54% | 686 / 122 |
| similarity | 2,409 | 803 (723 / 80) | 49% | 582 / 221 |
| random | same as pred_T2 | 808 (728 / 80) | 55% | 686 / 122 |

- The two rewards disagree often: on the 359 states in both kept sets, they pick the same chosen action in 102 and
  opposite actions in 70.
- Training (91 optimizer steps each, LoRA r=16, beta 0.1, lr 2e-5, 2 epochs): validation pair accuracy (80 pairs,
  noise about +-0.11) final 0.51 for pred_T2, 0.59 for random, 0.55 for similarity; training accuracy 0.9-1.0 in
  epoch 2 for all three. The policies move on their training pairs but the preferences do not generalize to new
  states.

## E. test_mini evaluation (pred_T2 2026-12-05 08:27 UTC; all four systems final 21:35 UTC, see E2)

Rubric coverage (gemini-3.8-flash, phase 1 judge unchanged), paired over 776 questions, paired bootstrap 95% CI
(`scripts/eval_compare.py`, `data/phase2/eval/compare__dpo_pred_T2.md`). One run per question per system.

| Subset | Released DR Tulu | DPO pred_T2 | Difference | 95% CI | n |
|---|---|---|---|---|---|
| All | 0.7743 | 0.7823 | +0.0080 | [-0.0012, +0.0168] | 776 |
| Explainer domains (no B&E) | 0.7729 | 0.7814 | +0.0086 | [-0.0009, +0.0178] | 726 |
| Business & Economics (unseen domain) | 0.7956 | 0.7948 | -0.0008 | [-0.0321, +0.0290] | 50 |
| Engineering | 0.7881 | 0.7929 | +0.0049 | [-0.0158, +0.0253] | 108 |
| Health Sciences & Medicine | 0.7706 | 0.7681 | -0.0025 | [-0.0214, +0.0165] | 181 |
| Humanities & Arts | 0.7101 | 0.7362 | +0.0261 | [+0.0044, +0.0487] | 111 |
| Life & Earth Sciences | 0.7795 | 0.7951 | +0.0156 | [-0.0067, +0.0399] | 107 |
| Physical & Theoretical Sciences | 0.8297 | 0.8382 | +0.0085 | [-0.0124, +0.0279] | 110 |
| Social Sciences | 0.7617 | 0.7676 | +0.0059 | [-0.0273, +0.0395] | 109 |

Behaviour (all 776 ok for both): tool calls 3.20 vs 3.27 (+0.07, se 0.02), S2 calls 2.62 vs 2.60, Serper 0.56 vs
0.66 (+0.09, se 0.05), browse 0.02 vs 0.02, answer words 2,027 vs 2,002 (-25, se 20), distinct citations 10.37 vs
10.67 (+0.30, se 0.17).

Citation grounding (local NLI, DeBERTa-v3-large-mnli, phase 1 threshold; `scripts/grounding_eval.py`, 12:50 UTC),
paired bootstrap:

| Metric | Released | DPO pred_T2 | Difference | 95% CI | n |
|---|---|---|---|---|---|
| Cited statements entailed by their cited snippets | 0.698 | 0.696 | -0.002 | [-0.019, +0.014] | 774 |
| Answer sentences with >= 1 supported citation | 0.539 | 0.535 | -0.004 | [-0.017, +0.009] | 776 |
| Same, explainer domains (no B&E) | 0.545 | 0.537 | -0.007 | [-0.021, +0.006] | 726 |

Citations per answer (all cite tags, not distinct ids): 48.1 vs 47.8.

Reading: a small, not significant gain (+0.8 points, CI just includes 0) with almost unchanged behaviour, so the
policy moved very little. Humanities & Arts is the only domain with a CI above 0; with 7 domains tested this is
exploratory. Grounding is unchanged (CIs within +-0.02), so the policy did not become more (or less) faithful to its
sources either. Because the overall difference is borderline, the random-pairs DPO model is also evaluated: it
tells whether any small DPO perturbation gives a similar shift (the explainer reward would then add nothing).

### E2. All four systems (2026-12-05 21:35 UTC, final)

Similarity and random-pairs runs were made with a new Serper key, after a pause for the outage (12:10–16:50 UTC).
All 776 runs are ok for each system with 0 tool errors (`scripts/tool_error_scan.py`). Same judge, run on Vertex.
Files: `data/phase2/eval/compare__dpo_pred_T2+dpo_similarity+dpo_random.md` (vs released),
`compare__dpo_pred_T2+dpo_similarity__vs_dpo_random.md` and `compare__dpo_pred_T2__vs_dpo_similarity.md` (direct
paired comparisons). Figure: `docs/figures/testmini_rubric.png`.

Rubric coverage, paired over 776 questions:

| System | Rubric | vs released [95% CI] | vs DPO random [95% CI] |
|---|---|---|---|
| Released DR Tulu | 0.7743 | – | – |
| DPO random pairs (control) | 0.7785 | +0.0041 [-0.0040, +0.0122] | – |
| DPO similarity (baseline reward) | 0.7774 | +0.0031 [-0.0056, +0.0117] | -0.0010 [-0.0096, +0.0073] |
| **DPO pred_T2 (explainer reward)** | **0.7823** | +0.0080 [-0.0012, +0.0168] | +0.0038 [-0.0051, +0.0129] |

- pred_T2 vs similarity, direct: +0.0049 [-0.0041, +0.0135].
- Explainer domains (no B&E), vs released: pred_T2 +0.0086, similarity +0.0043, random +0.0055 (all CIs include 0).
- Business & Economics (unseen domain, n=50): pred_T2 -0.001, similarity -0.015, random -0.016 (all CIs include 0).
- Per domain, vs released, only one system-domain cell per system has a CI above 0, and never the same domain:
  pred_T2 Humanities +0.026, similarity Life & Earth +0.029, random none. With 7 × 3 tests this is what chance
  gives.

Grounding and behaviour (vs released unless stated):

| Metric | Released | Random | Similarity | pred_T2 |
|---|---|---|---|---|
| Cited statements supported (NLI) | 0.698 | 0.693 | 0.697 | 0.696 |
| Sentences with a supported citation | 0.539 | 0.540 | 0.543 | 0.535 |
| Tool calls / question | 3.20 | 3.20 | 3.25 | 3.27 |
| Google (Serper) searches / question | 0.56 | 0.56 | 0.66 | 0.66 |
| Answer words | 2,027 | 2,028 | 2,034 | 2,002 |
| Distinct citations | 10.37 | 10.37 | 10.63 | 10.67 |

- Random-pairs DPO leaves behaviour exactly where it was: tool calls, Google use, length and citations all match
  released.
- Both real rewards add about 0.1 Google searches per question:
  - vs random, pred_T2 +0.097 [+0.006, +0.184] and similarity +0.101 [+0.012, +0.192];
  - total tool calls vs random: pred_T2 +0.072 [+0.023, +0.120], similarity +0.050 [+0.004, +0.098].

  So the reward-based DPO did change the policy in a consistent direction, the same for both rewards. Grounding
  does not differ between any two systems (all CIs within ±0.025).

**Reading (final DPO result):**
1. No DPO model improves rubric coverage significantly over released DR Tulu.
2. The explainer reward is not significantly better than the random-pairs control (+0.004) or the similarity reward
   (+0.005). Random pairs alone give +0.004, so about half of pred_T2's +0.008 point estimate is what any small DPO
   update on these states does.
3. The real rewards shifted behaviour (slightly more Google search) where random pairs did not, so the learned
   preferences are not pure noise. The shift is not in a direction the rubric rewards.
4. This matches the oracle check (G): the explainer ranks actions by what will be cited, not by answer quality, so
   optimizing it should not be expected to raise the rubric.

## G. Oracle check: do the step scores predict what a step does to the final answer? (2026-12-05 12:45 UTC)

Design: PHASE2.md section 4b, fixed before any rollout. 200 states from the DPO-state questions, i.e. the same kind of
states the DPO reward was applied to (the question is whether the reward ranks actions correctly there). Per
state 3-4 candidate search actions with the same tool and different result sets (707 candidates). For each
candidate, 2 continuations of released DR Tulu from prefix + candidate + its tool output (1,414 runs; 1,385 ok,
29 failed on Google search after the Serper credits ran out at ~11:50 UTC, reported as missing; no ok run had a
tool error, checked by `scripts/tool_error_scan.py`). All 1,385 judged with the phase 1 rubric judge (batch 1,139
runs, Vertex 246 runs). Outcome per candidate = mean over its continuations. Statistic = Spearman correlation
between a decision-time score and the outcome across the candidates of a state, averaged over states;
state-clustered bootstrap 95% CI (`scripts/oracle_analysis.py`, `data/phase2/oracle/analysis.md`).

| Score (decision-time) | Final-answer rubric (184 states) | Fraction of the candidate's sources cited (171 states) |
|---|---|---|
| pred_T2 (explainer, the DPO reward) | +0.017 [-0.075, +0.107] | **+0.238 [+0.144, +0.329]** |
| pred_T1 (explainer) | +0.041 [-0.054, +0.134] | +0.053 [-0.037, +0.145] |
| similarity to the question (baseline reward) | +0.040 [-0.055, +0.131] | +0.038 [-0.059, +0.139] |
| features ridge (rank, step, tool, #sources, length, similarity -> T2) | +0.043 [-0.054, +0.135] | **+0.334 [+0.239, +0.424]** |
| random | -0.013 [-0.102, +0.084] | -0.019 [-0.113, +0.072] |

- pred_T2 minus similarity: rubric -0.023 [-0.149, +0.103]; cite +0.199 [+0.075, +0.320].
- Outcome reliability: within a state, the rubric of a candidate's first and second continuation correlates at
  r = 0.24 (688 candidates). So about a quarter of the within-state rubric variance is due to which action was
  taken; the 2-continuation mean has reliability ~0.39, which caps the observable correlation of a perfect score at
  ~0.62. All scores are far below that cap.
- Descriptive (same continuations, not decision-time): rubric vs fraction of candidate sources cited +0.034
  [-0.065, +0.128]; rubric vs answer words +0.166 [+0.067, +0.257].
- An early look at the first 54 judged states showed pred_T1 at +0.18 on rubric; with all 184 states it is +0.04.
  Only the full-set numbers are reported as results.

Reading:
1. **The explainer predicts what the agent does with a source, not whether the answer gets better.** pred_T2
   ranks candidates by how much of their content gets cited downstream (+0.24) clearly better than similarity
   (+0.04), but neither it nor any other score ranks candidates by final-answer rubric (all within +-0.05 of 0).
2. **Citation is not quality here.** Whether a candidate's sources end up cited is unrelated to the rubric of the
   resulting answer (+0.03). A reward built on deletion influence (which is measured through citation and
   answer change) therefore pushes the policy toward cited sources, not better answers. This explains the DPO
   result in E: near-chance validation accuracy and a small, not significant rubric change.
3. **The step choice matters a little, but no cheap score sees it.** About 24% of within-state rubric variance
   comes from the action taken; none of the decision-time scores (explainer, similarity, simple features) captures
   it. A step-level reward for this agent would need a different target (e.g. continuation outcomes themselves).
4. The simple feature model beats the explainer on citation (+0.33 vs +0.24), consistent with B2 (the explainer
   adds little beyond rank, position and similarity).

## F. Spend ledger
| Item | Provider | Runs | USD |
|---|---|---|---|
| Released DR Tulu test_mini rubric | gemini-batch | 776 | 3.65 |
| DPO pred_T2 test_mini rubric | gemini-batch | 776 | 3.94 |
| Oracle continuations rubric | gemini-batch | 1,139 | 5.18 |
| Oracle continuations rubric | Vertex | 246 | 2.18 |
| DPO similarity test_mini rubric | Vertex | 776 | 7.17 |
| DPO random test_mini rubric | Vertex | 776 | 7.47 |
| **Total** | batch $12.78 of $13 cap; Vertex $16.82 of $23 cap | | **$29.60** |

Ledger copy: `results/phase2/judge_ledger.json`.
