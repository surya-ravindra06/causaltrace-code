# Phase 2 runbook (what was run, in order)

Conventions: `$P=$P`. Code is synced from the laptop with
`NODE=<compute node> bash scripts/sync_to_babel.sh`. Jobs are submitted from the laptop with
`ssh babel "sbatch ..." < slurm/<file>.sbatch`. The login node is used only for `sbatch`, `squeue -u $USER` and
`scancel`. Every job checks `causaltrace/SYNC_TOKEN` (phase 2: `p2_1796381050`).

## 0. Allocation and environment (2026-12-04 ~10:45 UTC)
- `ct_dev` (11384945): dei-group, 1× A6000, 2 days. A holder job for building environments, exports and small
  steps (`srun --jobid=11384945 --overlap ...`).
- Training env `$P/envs/train`: venv from the dr_agent Python 3.10 with torch 2.6.0+cu124, transformers 4.56.2,
  peft 0.21.3, trl 0.23.1, scikit-learn, scipy. The freeze is in `$P/envs/train_freeze.txt`
  (script: `data/logs/phase2/build_train_env.sh`).
- Models downloaded to `$HF_HOME`: Qwen/Qwen3-4B-Base, Qwen/Qwen3-1.7B-Base (DR-Tulu-8B, Qwen3-8B and
  Qwen3-Embedding-0.6B were already cached).

## 1. Query sets
```
python causaltrace/scripts/build_phase2_queries.py
```
- `data/phase2/queries_test_mini.jsonl`: all 776 test_mini questions.
- `data/phase2/queries_dpo_states.jsonl`: 988 questions (Humanities has only 155 eligible, the other 5 domains
  166–167 each), from full minus test_mini, test, valid and the 300 phase 1 queries. Seed 20261204.

## 2. Base runs (released DR Tulu), started 10:47 UTC
4 jobs (each submitted as a dei + preempt sibling pair; the first to start cancels the other):

| Job name | Query set | Runs dir | Rotation |
|---|---|---|---|
| ct_ev_states_0/1 | queries_dpo_states | phase2/dpo_states/runs | 0/2, 1/2 |
| ct_ev_base_0/1 | queries_test_mini | phase2/eval/dr_tulu_released/runs | 0/2, 1/2 |

`CT_SYSTEM=dr_tulu_released CT_RATE_JOBS=4` (S2 0.85 req/s split 4 ways).
Finished 14:35 UTC (~3 h 50 min): **test_mini 776/776 ok, DPO-state questions 988/988 ok** (every query has a final
ok base run; transient tool errors were retried, never cached). Query locks under
`data/locks/q__phase2__...` let both jobs of a set walk the whole list without running a query twice.

## 3. Explainer data
```
srun --jobid=11384945 --overlap --gres=gpu:1 python causaltrace/scripts/export_explainer_data.py
```
Trajectories are rebuilt from the base run's recorded segments (up to and including the source's tool output),
because `prefix_keep_file` is empty for some sites. The script reads the merged labels file (shard parts are skipped;
a first attempt picked a 171-row shard because shard names sort later, which is now fixed).

Result (`data/phase2/explainer/meta.json`):
- 2,079 sites; folds of 424 / 418 / 416 / 404 / 417 sites.
- 337 review-like titles; **72 survey-flagged sources** (review-like title and source–rubric similarity ≥ 0.739,
  the 90th percentile).
- **Flagged sources are influential 48.6% of the time vs 16.3% for all others.** The contamination concern is real,
  and flagged sources are masked from the DPO reward.

## 4. Explainer training / evaluation
- Debug run (Qwen3-1.7B-Base, 48 examples, 1 epoch, fold 0, on ct_dev). It caught a bf16/fp32 loss dtype bug (fixed)
  and measured 2.3 s/example at a mean of 3.8k tokens on an A6000.
- Main runs (2026-12-04 11:12 UTC), Qwen3-4B-Base, 2 epochs, lr 1e-4 (LoRA) / 1e-3 (head), accum 8, LoRA r=16,
  max 8,192 tokens. One job per holdout via `slurm/p2_gpu.sbatch` (dei A6000 + preempt 80/96 GB siblings):
  `ct_p2_ex_f0..f4` (`--holdout fold:K`), `ct_p2_ex_test` (`--holdout split:test`), `ct_p2_ex_all`
  (`--holdout none`: the model used to score DPO candidates).
- Speed: about 15 s per optimizer step (8 examples) on 80 GB preempt GPUs, so a fold takes ~1.7 h; about 42 s per step
  on an A6000, ~5 h. Folds 2 and 4 got preempt GPUs (v5-28, u5-32) and finished at 13:00 UTC with complete
  predictions (416 / 417 rows). Slurm then put the finished f2 job record into "launch failed, requeued, held";
  it was cancelled (11385190) so it cannot rerun.
- Evaluation and gate: `envs/train/bin/python causaltrace/scripts/eval_explainer.py --model Qwen3-4B-Base`.

## 5. DPO
- States, stage A (2026-12-04 11:30 UTC):
  `python causaltrace/scripts/dpo_sample.py --make-states --sources train` gives **714 states from 240 train-split
  queries** (631 snippet_search, 83 google_search; prior tool calls 0/1/2/3+: 221/225/227/41). State choice is
  seeded per query, so these stay valid when the DPO-state queries are added (stage B, `--sources all`, after
  their base runs finish).
- Sampler, early start: `ct_ev_dposample_0` (`slurm/eval_gen.sbatch` with
  `CT_P2_CMD='dpo_sample.py --sample --concurrency 8'`) at `CT_S2_RATE=0.12` so the total S2 rate stays under 1 req/s
  while the 4 base-run jobs use 0.85. It is resumable (one file per state) and restarts at the full rate after the
  base runs.
- States, stage B (14:40 UTC): `python causaltrace/scripts/dpo_sample.py --make-states --sources all` gives
  **2,500 states from 1,228 queries** (all 714 stage A states kept + 1,786 from the DPO-state questions;
  copy of stage A in `states_stageA.jsonl`).
- Sampler, full rate (14:38 UTC): the early job (66 states done) was cancelled, and two jobs were submitted,
  `ct_ev_dposample_1/2`, each a dei + preempt sibling pair, `CT_S2_RATE=0.85 CT_RATE_JOBS=2`,
  `CT_P2_CMD='dpo_sample.py --sample --concurrency 8 --rotate {0,1} --num-shards 2'` (they start at opposite ends of
  the state list). Script: `data/logs/phase2/submit_sampler.sh`. Check of the first 17 states: 102 candidates, 101
  search calls (87 snippet_search, 14 google_search), 1 without a tool call, 0 errors, 6/6 distinct responses in every
  state, 4.3 of 4.8 sources per candidate new to the prefix.
- **Serper main key exhausted** (first "Not enough credits" between 15:35 and 15:50 UTC, during sampling; the base
  runs had finished at 14:35 and none was affected). The harness treats it as a transient tool error: retried with
  backoff, never cached, never shown to the agent. A call that still fails becomes an `error` candidate, which is
  excluded. No written state file contained a credit error. All the affected calls were still retrying when the jobs
  were cancelled. Switch (16:00 UTC, per the user's instruction to use the backup key once the main one runs out):
  `$P/env.sh` now sources `secrets/serper_backup.env` last and sets `SERPER_API_KEY` from it (backup of the old
  env.sh in `data/logs/phase2/`). Checked with one search: HTTP 200, 7 organic results; the key was never printed.
  The samplers were cancelled and resubmitted (same script) so their MCP servers pick up the new key; 418 states
  were already done.
- S2 429s: 32 of 2,508 candidates in the first 418 states failed after 14 retries (S2 429). States with any
  `error` candidate are resampled at the end (same seeds; tool results are cached).
- Sampler incidents: the dei copy never started (per-user dei job limit, `QOSMaxJobsPerUserLimit`), and the preempt
  copy was preempted three times before its 4th start (L40s on x5-32, 13:02 UTC). Fix made before running several
  sampler jobs at once (13:15 UTC): `dpo_sample.py` now re-checks whether a state's file exists after it gets a
  concurrency slot. The first check ran when the job started, so two jobs could otherwise sample the same state.

- Final explainer (`Qwen3-4B-Base__none`, all 2,079 sites) finished 17:40 UTC (A6000, 6.1 h).
- Candidate scoring, `scripts/dpo_score_pairs.py` (rewritten before first use, 17:00 UTC):
  - Speed: sources in one candidate share question + trajectory, so that prefix is encoded once and its KV cache
    reused for a batch of source suffixes (`explain_cached`; `fmt.build_input_parts` gives prefix/suffix whose
    concatenation equals `build_input_ids`). Check (`--check 2`, 12 candidates, 55 sources): largest difference from
    the plain full forward 0.035 / 0.070 / 0.086 (T1 z, T2 z, influence logit), i.e. bf16 noise; 2–3.5× faster.
  - Per-state score files `dpo/scores/<state_id>.json` (re-scored if the candidate file changed); shards by a stable
    hash of the file name; `--loop` keeps scoring new candidate files until no sampler job remains.
  - Pair logic change: search candidates with no eligible source now count (V = 0, e.g. a search that returns only
    sources already seen), not dropped. Diagnostics added per pair set for the length confound (V is a sum, so a
    reward could just prefer returning more sources): fraction of pairs whose chosen action has more eligible
    sources, means for chosen vs rejected.
  - Embeddings: the scorer's embedder equals `Models.embed` used for the explainer data (same model, last-token
    pooling, left padding, max 512 tokens), so similarities and the survey threshold (0.739) are on one scale.
  - Launched 17:48 UTC: `ct_p2_score_0..3` (`slurm/p2_gpu.sbatch`, `CT_ENV=train`,
    `CT_CMD='dpo_score_pairs.py --loop --shard i --num-shards 4'`), each a dei + preempt sibling pair.
- `train_dpo.py`: `--tag` added so smoke tests write to `models/<tag>/`, not the real model directories.
- Count matching for pairs (18:05 UTC, before any training): see PHASE2.md section 4. Partial check:
  `dpo_score_pairs.py --pairs-only --partial` (writes `*__partial` files only).
- DPO smoke test (18:02 UTC, A6000): `train_dpo.py --pairs pred_T2__partial --limit 40 --epochs 1 --accum 4
  --tag smoke_T2` (36 train / 4 validation pairs). Reference log-probs, training, validation, LoRA save and merge all
  ran: 8.7 s per pair on a 48 GB A6000, merged model 16 GB. Full run projection: about 4 h on an A6000, 1.5–2 h on an
  80 GB GPU.
- Merged-model serving check (18:20 UTC): `ct_ev_smoke`, `slurm/eval_gen.sbatch` with
  `CT_TULU_MODEL=<smoke_T2/merged>`, 10 DPO-pool questions (`queries_smoke10.jsonl`, not test_mini),
  `CT_S2_RATE=0.08` so the samplers keep their S2 budget. **10/10 runs ok** (vLLM served the merged weights under
  the DR Tulu name; records carry `system=smoke_T2` and the merged path), 6–9 min per question.
- Throughput fix (18:55 UTC): sampler 2's preempt copy had been preempted 4 times (each restart reloads vLLM,
  ~25 min), so effectively one sampler ran at half the S2 budget (~4 states/min). Cancelled it and the 4 scoring
  shards (they were mostly idle; one A6000 scores ~10 states/min) and resubmitted sampler 2 on dei only plus one
  looping scorer `ct_p2_score_all` (`--loop --shard 0 --num-shards 1`).
- Error states: 32 states whose candidates included tool failures (28 S2 429s after 14 retries, 4 others), all at
  list positions sampler 1 had passed, moved to `candidates_with_errors_replaced/`. Sampler 2 (rotation 1) walks
  back over those positions at the end and resamples them (same seeds); the scorer re-scores changed files.

- Sampling finished 00:55 UTC (2026-12-05): 2,500 states x 6 = 15,000 candidates (14,588 search, 270 no tool
  call, 58 non-search tool, 84 tool errors after retries). Error candidates are excluded from pairs. The other 5
  candidates of those states are used: errors are API failures, not a property of the sampled action. Both samplers
  logged `errors: 0` at the job level; transient tool errors were retried (1,596 + 1,162 retries).
- Final pairs (00:58 UTC): `envs/train/bin/python causaltrace/scripts/dpo_score_pairs.py --pairs-only` (count
  matched). pred_T2 808 kept of 2,424 states with a pair; similarity 803 of 2,409; random 808 (same states as
  pred_T2: two random distinct candidates from the same tool/eligible-count group, random orientation).
- Pair diagnostics (before training): chosen vs rejected eligible sources equal in 100% of pairs; action length
  balanced (chosen longer in 54% / 49% / 55% of pred_T2 / similarity / random pairs; mean 1,740 vs 1,689 chars
  for pred_T2). pred_T2 and similarity share 359 states; same chosen action in 102, opposite in 70. Tool mix of
  kept pairs: pred_T2 686 snippet_search / 122 google_search; similarity 582 / 221.
- DPO training launched 01:00 UTC (defaults: LoRA r=16, beta 0.1, lr 2e-5, 2 epochs, accum 16, 10% validation):
  - `ct_p2_dpo_pred_T2` 11394297, dei A6000 s9-24 (`slurm/p2_gpu.sbatch`, `CT_ENV=train`,
    `CT_CMD='train_dpo.py --pairs pred_T2'`, `--mem=96G`).
  - `ct_p2_dpo_random` 11394299, dei A6000 t9-24 (its 80/96 GB preempt sibling was cancelled on start).
  - similarity: all 16 dei A6000s were busy, so it runs inside the held dev allocation `ct_dev` (11384945, A6000,
    64 GB RAM): `srun --jobid=11384945 --overlap ... train_dpo.py --pairs similarity`, log
    `data/logs/phase2/dpo_similarity_ctdev.log`. Same code and arguments.
  - Dei only on purpose: `train_dpo.py` cannot resume, and preempt jobs were preempted repeatedly earlier.

- DPO results (05:35 UTC): pred_T2 and random finished and merged (91 steps, ~4.4 h on an A6000 incl. reference
  log-probs and merge). Validation accuracy (80 pairs) stayed near chance for pred_T2 (0.50-0.60, final 0.51) while
  training accuracy reached 0.9-1.0 in epoch 2: the policy moves (train margin ~0.2-0.3) but the preferences do
  not generalize to new states. Random pairs: validation 0.55-0.66 (final 0.59), i.e. the 80-pair validation is
  noisy at about +-0.11. A stronger run (higher lr / more epochs) was considered and dropped: the failure mode is
  generalization, not undertraining. Models are evaluated as trained.
- test_mini eval, DPO pred_T2 (05:38 UTC): `ct_ev_dpo_T2_{0,1}` (`slurm/eval_gen.sbatch`, dei A6000:2 + preempt
  48/80/96 GB sibling each, `CT_TULU_MODEL=data/phase2/dpo/models/pred_T2/merged CT_SYSTEM=dpo_pred_T2
  CT_RUNS_DIR=phase2/eval/dpo_pred_T2/runs CT_QFILE=data/phase2/queries_test_mini.jsonl CT_ROT=k CT_NROT=2
  CT_RATE_JOBS=2`). Full S2 rate for pred_T2 first; similarity follows when its training ends.

- Similarity DPO killed at step 69/91 (05:33 UTC). Cause: it was launched with `srun --overlap` from an ssh
  session on t9-24, and pam_slurm_adopt had adopted that ssh session into the newest job on the node
  (`ct_p2_dpo_random`), not into `ct_dev`. When the random job ended, its cgroup (with our srun client) was killed.
  Lesson: never launch long work from an ssh session on a node that runs other jobs of ours; submit with sbatch.
  Partial run kept in `models/similarity__killed_step69/`.
- `train_dpo.py` resume (06:20 UTC): reference log-probs cached in `models/<name>/ref_logps.json`; every 10
  optimizer steps a checkpoint (`ckpt/adapter.safetensors`, `ckpt/state.pt` with optimizer, scheduler, data order,
  RNG states, elapsed time); on start an existing checkpoint is resumed and train_log is truncated to that step.
  Smoke test (`--pairs pred_T2 --limit 24 --epochs 1 --accum 1 --no-merge --tag smoke_resume`, run twice): the
  resumed run loaded the cached reference log-probs, resumed at step 20 and reproduced step 21 exactly (loss 0.5806);
  step 22 differed (dropout randomness after resume is not bit-identical). Without a resume the code path is
  unchanged except for writing checkpoints, so pred_T2/random (old code) and similarity (new code) are comparable.
- Similarity DPO resubmitted 06:24 UTC: `ct_p2_dpo_similarity` 11398250 (dei A6000 t9-24; preempt 80/96 GB sibling
  11398251 cancelled on start). Fresh start (nothing reused from the killed run).
- Extra explainer analyses (06:45 UTC): `envs/train/bin/python causaltrace/scripts/explainer_extra.py` ->
  `data/phase2/explainer/extra__Qwen3-4B-Base.{json,md}` (results doc B2).
- Oracle check (redesign, PHASE2.md 4b):
  - `CT_RUNS_DIR=phase2/oracle/runs python causaltrace/scripts/oracle_rollouts.py --select` (dr_agent env) ->
    `data/phase2/oracle/items.jsonl`: 1,297 eligible states, 200 selected (107 with 4 candidates, 93 with 3),
    707 candidates, 1,414 continuations; 660 snippet_search / 47 google_search candidates; all 6 domains;
    1-3 prior tool calls. Candidates deduplicated by result set (same sources from differently worded queries
    would give no contrast).
  - First job 06:37 UTC: `ct_ev_oracle_0` 11398431 (`slurm/eval_gen.sbatch`, dei A6000:2, `CT_RUNS_DIR=phase2/oracle/runs
    CT_QFILE=data/phase2/queries_dpo_states.jsonl CT_SYSTEM=dr_tulu_released CT_S2_RATE=0.15 CT_RATE_JOBS=1
    CT_P2_CMD='oracle_rollouts.py --run --rotate 0 --num-shards 3'`). Low S2 rate while the pred_T2 eval uses
    0.85 req/s; more oracle jobs at full rate once that eval ends.
  - Judging: `judge_eval.py --oracle` (same scorer, ledger and caps; scores in `data/phase2/oracle/scores/rubric/`).
    Analysis: `scripts/oracle_analysis.py` (train env).
  - More oracle jobs at 08:15 UTC: `ct_ev_oracle_1` 11399452 and `ct_ev_oracle_2` 11399455 (same command,
    `--rotate 1/2`, `CT_S2_RATE=0.70 CT_RATE_JOBS=2`). First partial judge pass `ct_p2_judge_or1` 11399586
    (gemini-batch, `--cap-usd 13`): 416 continuations ok, $1.86 (batch total $9.46).
- Similarity DPO finished 12:02 UTC (91/91 steps, ~5.1 h of training; merged to `models/similarity/merged`).
  Validation accuracy 0.46-0.61 over training, final 0.55; training accuracy 0.9-1.0 in epoch 2 (same pattern as
  pred_T2).
- **Serper outage (found 12:10 UTC).** All three Serper keys on Babel (`secrets/causaltrace.env`, `serper.env`,
  `serper_backup.env`; checked by HTTP status only) return `400 Not enough credits`. The first failed oracle
  continuation is at 11:50 UTC; the last continuation with a working Google search started 10:05 UTC.
  - Effect on the oracle: none on the data already collected. The harness never marks a run "ok" after a tool
    failure: it retries the tool 14 times, then fails the attempt and retries the run (up to 8 attempts).
    `scripts/tool_error_scan.py phase2/oracle/runs` -> `data/phase2/oracle/tool_errors.json`: 0 of the 1,385 ok
    continuations had any tool error after the prefix. The 29 failed continuations (2.1%; all
    `tool_infra_error: google_search failed after 14 tries`) are reported as missing. `ct_ev_oracle_0/2` were
    cancelled at 12:16 UTC because every continuation left needed Google search.
  - Effect on the earlier evals: none. The pred_T2 test_mini logs have 0 "Not enough credits" lines.
  - Effect on what is left: the random-pairs and similarity test_mini evals cannot run until Serper credits are
    back (DR Tulu makes ~0.6 Google searches per question, ~1,000 credits for both systems). Running them without
    Google search would confound the comparison with released DR Tulu and pred_T2, which had it.
  - Code: `judge_eval.py --oracle` judges clean continuations first (`--oracle-clean-only` skips the others);
    `oracle_analysis.py --subset clean_states|clean_runs|all` (identical here because no ok run had an error).
- Oracle judging, second batch pass (12:20 UTC): `ct_p2_judge_or2` 11401851 (gemini-batch, `--cap-usd 13`), for
  the 969 continuations not yet judged, until the batch cap is reached. The rest go to Vertex.
  - `ct_p2_judge_or2` 11401851: 566 ok, $2.56. `ct_p2_judge_or3` 11401913: 157 ok, $0.76 (batch total $12.78 of
    the $13 cap; AI Studio budget ~$15).
  - `ct_p2_judge_or4` (12:30 UTC): `CT_JUDGE_PROVIDER=vertex`, `judge_eval.py --oracle --cap-usd 23
    --concurrency 16` for the last 246 continuations (~$2.5). Vertex keeps ~$20 for the random/similarity evals
    (2 x 776 runs at ~$0.010) if Serper credits come back.
- Citation grounding (12:37 UTC, `scripts/grounding_eval.py`, local NLI, no web or Gemini): `ct_p2_ground1`
  11402035 (preempt A100) for `dr_tulu_released`, `ct_p2_ground2` 11402052 (dei A6000) for `dpo_pred_T2`. One job
  per system because sbatch `--export` splits values on commas (`--systems a,b` arrived as `--systems a`).
  `eval_compare.py` now reads the two metrics grounding_eval writes (`cite_support_rate`,
  `grounded_sentence_rate`); it used to look for a `grounded_frac` field that does not exist.
- **Serper restored (16:50 UTC).** New key from the user written to `secrets/serper_backup.env` (mode 600, same
  variable `SERPER_API_KEY_BACKUP`, which `env.sh` exports as `SERPER_API_KEY`); the exhausted file is kept as
  `serper_backup.env.exhausted_20261205`. Checked by HTTP status only: 200, account balance 2,499 credits (the
  two evals need ~1,000).
- test_mini evals, random pairs and similarity (16:52 UTC): `ct_ev_dpo_{random,similarity}_{0,1}` (11404146-53;
  `slurm/eval_gen.sbatch`, dei A6000:2 + preempt 48/80/96 GB sibling each; `CT_TULU_MODEL=data/phase2/dpo/models/<sys>/merged
  CT_SYSTEM=dpo_<sys> CT_RUNS_DIR=phase2/eval/dpo_<sys>/runs CT_QFILE=data/phase2/queries_test_mini.jsonl CT_ROT=k
  CT_NROT=2 CT_RATE_JOBS=4`, i.e. 4 jobs share 0.85 S2 req/s). Same agent, tools, cache and decoding as the
  released and pred_T2 evals.
- **babel-s9-24 NFS read errors (17:15 UTC).** On s9-24, vLLM's Qwen3-8B (browse model) hit `OSError: [Errno 5]
  Input/output error` while reading its checkpoint from `$D/hf_cache` and the engine failed to start, in all three
  eval jobs placed there (`ct_ev_dpo_random_0/1`, `ct_ev_dpo_similarity_1`); the job would have waited ~1 h in the
  health-check loop. `ct_ev_dpo_similarity_0` on t9-24 loaded the same files fine. The three were cancelled before
  producing any run and resubmitted with `--exclude=babel-s9-24` (dei + preempt sibling each; 11404374-80).
  Lost: ~30 min. The monitor now also flags `Engine core initialization failed` and failed health checks.
  18:30 re-test (`ct_nfstest` 11404984, CPU-only, pinned to s9-24, `cat` of each shard): shard 1 took 254 s and
  shard 2 failed with the same I/O error, so s9-24 stays excluded. t9-24 is full (5 GPUs droytbur, 1 `ct_dev`, 2
  similarity_0) and preempt has ~765 pending jobs ahead of ours (priority 3104 vs up to 6880), so the resubmitted
  jobs are queued. This costs time, not results: with `--queries-file` **every job walks the whole list** (query
  locks; `--rotate` only sets the start), so similarity_0 alone finishes all 776 similarity questions, and
  random_0 (dei, reason `Resources`, next in line) takes its 2 GPUs when it ends. Throughput is bounded by the
  DR Tulu GPU (100% util, ~15 running requests; the Qwen browse GPU is near idle), about 3 questions/min per job.
- **Correction: the cause was damaged model files on NFS, not s9-24 (18:50 UTC).** `ct_ev_dpo_random_1`
  (11404377) started on preempt babel-n9-24 and hit the same `Errno 5` on the same Qwen3-8B shards (2, 3, 4).
  - The shard blobs in `hf_cache/hub/models--Qwen--Qwen3-8B/blobs/` were symlinks into the deduplicated store
    `hf_cache/blobs/xx/...`, whose blocks on `nas1` return I/O errors.
  - t9-24 had all five shards in its page cache (1 TB RAM) from earlier loads, so it read them instantly with
    correct SHA-256 (HF blob names are the file hashes). That is why every job on t9-24 worked.
  - `cp` failed with EIO: it uses an NFS server-side copy, so the server reads its bad blocks.
  - **Repair** (on t9-24): `dd if=<blob> of=<blob>.new conv=fsync` (a client-side read from cache), check
    `sha256sum` against the blob name, then `mv -f` over the symlink. Done for all 5 shards, so they are now regular
    files; old targets are listed in `hf_cache/hub/models--Qwen--Qwen3-8B/replaced_symlinks_20261205.txt`, and the
    shared store is untouched.
  - **Verified** from s9-24 (`ct_nfstest2` 11405303): all 5 shards MATCH, 2-6 s each.
  - **Jobs:** random_1 (n9-24, which would have hung in the health loop) was cancelled and resubmitted without the
    s9-24 exclusion (11405317 dei / 11405318 preempt). random_0 and similarity_1 started on t9-24 at 18:46 and run
    normally. No eval data was affected: no job ever got past the health check with a broken model.
  - **Lesson:** an I/O error on one node can be bad storage blocks hidden by another node's page cache. Test reads
    from a node that has not loaded the file recently.
- `oracle_analysis.py` fix: the parsed arguments were named `a` and were overwritten later by an array
  (AttributeError at the end of the first run); renamed to `args`. Added descriptive rows for the rubric outcome
  (within-state association of rubric with cite / words / calls of the same continuations; not decision-time).

## 6. Evaluation
- Rubric judge, released DR Tulu on test_mini (16:29 UTC): `ct_p2_judge_base` (`slurm/p2_gpu.sbatch` on dei CPU,
  `--gres=none`, `CT_ENV=judge CT_JUDGE_PROVIDER=gemini-batch CT_BATCH_STORE=phase2`,
  `CT_CMD='judge_eval.py --systems dr_tulu_released --cap-usd 13'`). **776/776 ok in 7 minutes, $3.65** (ledger
  `data/phase2/judge_ledger.json`).
- `eval_explainer.py` fix: its test-split block now waits for the run's `finished` marker (it
  crashed on an empty predictions file while that model was still predicting).
- **test_mini evals for similarity and random, completed (2026-12-05).**
  - Generation:
    - similarity: `ct_ev_dpo_similarity_0` 11404150 and `_1` 11404379, both on t9-24; done 20:15.
    - random: `ct_ev_dpo_random_0` 11404374 (t9-24) and `_1` 11405317 (s9-24, after the shard repair), plus
      helpers `ct_ev_dpo_random_q1` 11406181 and `_q3` 11406183. The helpers use `CT_ROT=1|3,CT_NROT=4`, so they
      start at 1/4 and 3/4 of the list, and were submitted automatically when the similarity jobs ended. Done 21:10.
    - 776/776 ok per system; `tool_error_scan.py`: 0 runs with tool errors.
    - Serper balance 2,499 → 1,563 after both systems (936 credits for 1,552 runs).
  - Judge (`slurm/p2_gpu.sbatch`, dei CPU `--gres=none`, `CT_ENV=judge,CT_JUDGE_PROVIDER=vertex`,
    `CT_CMD='judge_eval.py --systems <sys> --cap-usd 23 --concurrency 16'`, one job per system):
    - `ct_p2_judge_dpo_similarity` 11406192: 776 ok, $7.17, 14 min;
    - `ct_p2_judge_dpo_random` 11406918: 776 ok, $7.47.
    - Vertex total $16.82 of $23.
  - Grounding (`CT_ENV=dr_agent,CT_CMD='grounding_eval.py --systems <sys>'`, 1 GPU): 11406194 (preempt w5-16),
    11406919 (dei t9-24).
  - Comparisons (run directly over ssh, so commas are fine):
    - `eval_compare.py --systems dpo_pred_T2,dpo_similarity,dpo_random`, vs released;
    - `--systems dpo_pred_T2,dpo_similarity --ref dpo_random`;
    - `--systems dpo_pred_T2 --ref dpo_similarity`.
  - **Fix:** `eval_compare.py` named its output after `--systems` only, so a `--ref` run overwrote the vs-released
    file `compare__dpo_pred_T2.*`. The name now gets `__vs_<ref>` when the reference is not released. The
    vs-released file was regenerated and is identical to the earlier local copy (+0.0080 [-0.0012, +0.0168]).
    `make_figures.py` skips files whose `ref` is not released.

- **2026-12-05, backup and release:**
  - Archived `data/` (excluding `phase2/dpo/models` and `locks/`) on t9-24's local /tmp with tar + zstd: no tar errors, 1.47 GB.
  - Copied it to the author's Mac with rsync. sha256 OK and decompression test OK. Details in EXPERIMENTS.md, section "Local backup".
  - Removed the node temp copy and cancelled `ct_dev` 11384945. No Babel jobs remain.
