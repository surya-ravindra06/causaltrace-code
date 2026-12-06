# Released results

Everything here is small, text-free (no questions, prefixes, answers or source texts) and enough to reproduce every
number and figure in the project without a GPU, an API key, or the raw trajectories:

```bash
python scripts/summarize_results.py     # all headline numbers -> results/SUMMARY.md
python scripts/paper_figures.py         # all 29 paper figures -> docs/figures/paper/
```

[`SUMMARY.md`](SUMMARY.md) is the generated summary of all headline numbers.

## Layout

| Path | What it is | Produced by |
|---|---|---|
| `phase1/labels/sites__all__…_pairs_v1_k6__2026-12-03T080013.parquet` | **The phase 1 dataset:** one row per tested source (2,079 sites, 297 questions), K = 6 keep vs 6 delete | `scripts/run_scoring.py --stage labels` + `scripts/merge_labels.py` |
| `phase1/labels/LATEST_all.json` | pointer to the final full-run labels (and the shards they were merged from) | `merge_labels.py` |
| `phase1/labels/sites__pilot__…` | pilot labels (10 questions, 55 sites): `pairs_v1_nojudge` (T4/T5/T7 only), `pairs_v1` (K=4), `pairs_v1_k8` (K=8), `pairs_v1_k6` (first 6 of the K=8 runs) | same, with `--pilot` and `CT_LABEL_MAX_K` |
| `phase2/explainer/eval__Qwen3-4B-Base.json` | explainer evaluation: AUROC / Spearman with query-clustered bootstrap CIs for every scorer, subset (all, no-survey, 6 domains, original test split) and the phase 2 gate decision | `scripts/eval_explainer.py` |
| `phase2/explainer/extra__Qwen3-4B-Base.json` | stacking on simple features, partial Spearman, AUROC within strata (cited/uncited, S2/Google) | `scripts/explainer_extra.py` |
| `phase2/dpo/train_log__{pred_T2,similarity,random}.jsonl` | DPO training logs: per optimizer step loss, pair accuracy, reward margin, LR; validation accuracy/margin every few steps | `scripts/train_dpo.py` |
| `phase2/oracle/analysis.{json,md}` | oracle check: within-state Spearman of every decision-time score with every outcome, state-clustered CIs, outcome reliability | `scripts/oracle_analysis.py` |
| `phase2/eval/compare__*.{json,md}` | test_mini comparisons (paired bootstrap): rubric, grounding and behaviour per system vs released DR Tulu (`compare__dpo_pred_T2+dpo_similarity+dpo_random`), vs random pairs (`…__vs_dpo_random`), pred_T2 vs similarity (`…__vs_dpo_similarity`), overall and per domain | `scripts/eval_compare.py` |
| `phase2/figdata/*.csv`, `items_scored.jsonl` | per-item tables behind the figures (described below) | `scripts/export_figure_data.py`, `scripts/oracle_analysis.py` |
| `phase2/judge_ledger.json` | judge spend per evaluation batch (phase 2) | judge scripts |
| `inventory.json` | inventory of everything stored on the cluster: runs per collection, final statuses, attempt files, judged files, sizes | `scripts/export_figure_data.py` |

The raw data behind these files (every trajectory and attempt, prefixes, tool cache, judge requests/responses,
manifests with code snapshots: about 10 GB, 150k files) is kept off GitHub; see the main README.

## Phase 1 labels: column dictionary

One row = one **site** = (question, search step *t*, source *d*). A = keep runs, B = delete runs.

| Column(s) | Meaning |
|---|---|
| `site_id`, `query_id` | site and ResearchQA question ids |
| `step`, `step_position`, `step_tool` | edited search step (1-based), early/middle/late, `snippet_search` (Semantic Scholar) or `google_search` |
| `source_id`, `source_type`, `rank_in_step`, `n_sources_in_step` | the deleted source, its type, its rank in the tool output, and how many sources that output had |
| `snippet_id`, `url`, `paper_id`, `text_hash` | identifiers used to block the source in later tool outputs |
| `cited_in_base`, `selection_reason` | whether the base answer cited the source; how the site was picked (`cited`, `uncited`, `random`) |
| `split`, `domain`, `field` | survey-grouped 80/20 train/test split; ResearchQA domain and field |
| `site_valid`, `n_valid_A`, `n_valid_B`, `label_max_k` | site has enough valid runs; runs used per arm; K cap used for the label |
| `n_keep_total`, `n_delete_total`, `n_sham_total` | runs available per arm (sham only in the pilot) |
| `T1`, `p_T1`, `T1_per_run_A/B` | quality change: mean rubric coverage A − B (positive = the source helped); exact permutation p; per-run values (JSON) |
| `T2`, `p_T2`, `p_T2_one_sided`, `T2_cross_mean`, `T2_noise_floor`, `T2_n_used` | content change: mean claim drift over A×B pairs minus over A×A pairs (noise floor); permutation p-values |
| `T4…`, `T5…` | next-query shift and later-retrieval divergence, same structure as T2 |
| `T7`, `p_T7`, `T7_per_run_A/B` | change in the number of tool calls after step *t* (B − A) |
| `influential` | `p_T1 < 0.05 or p_T2 < 0.05` (nominal chance rate 9.75%) |
| `sham_*` | the same statistics with the sham arm (edit code path, nothing removed) as B; pilot only |
| `prefix_keep_file`, `pairs_file` | relative paths of the prefix and pairwise-claim files in the raw data |

## Figure tables (`phase2/figdata/`)

| File | One row per | Columns |
|---|---|---|
| `explainer_oof.csv` | deletion site (2,079) | targets (`influential`, `T1`, `T2`), features (`rank_in_step`, `step`, `step_tool`, `n_sources_in_step`, `source_len_words`, `sim_question`), `survey_flag`, `cited_in_base`, `fold`; out-of-fold scores: explainer (`ex_inf`, `ex_t1`, `ex_t2`) and feature models (`lr_inf`, `lr_t2`) |
| `dpo_candidates.csv` | DPO candidate action (15,000 = 2,500 states × 6) | `kind`, `tool_name`, `n_sources`, `n_eligible`, action values under each reward (`V_pred_T2`, `V_pred_T1`, `V_similarity`), `response_chars` |
| `dpo_sources.csv` | source returned by a search candidate (70,575) | `new`, `survey_flag`, `eligible`, `sim`, explainer predictions |
| `dpo_pairs.csv` | DPO preference pair (all reward sets) | `set`, `tool_name`, `gap`, `V_chosen`, `V_rejected`, eligible counts, response lengths |
| `items_scored.jsonl` | oracle candidate action (clean states) | scores (`V_*`), outcomes (`rubric`, `cite`, `any_cite`, `words`, `calls`), per-continuation rubric `rub_by_r` |
| `eval_per_question.csv` | (system, test_mini question): 4 × 776 | `rubric`, `cite_support_rate`, `grounded_sentence_rate`, `tool_calls`, `s2`, `serper`, `browse`, `words`, `citations`, `domain` |
