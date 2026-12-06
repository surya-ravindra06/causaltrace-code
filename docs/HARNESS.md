# Phase 1 harness: running the source-deletion experiment

Operational guide for the phase 1 harness: storage layout, how generation, judging and labelling were run, the
status log of the pilot and full run, and phase 1 deviations. Design and results are in
[`EXPERIMENTS.md`](EXPERIMENTS.md); the original spec is [`SPEC_deletion_experiment.md`](SPEC_deletion_experiment.md).
v1 overrides of the spec: metrics T1, T2, T4, T5, T7 only; judge = `gemini-3.8-flash` (only the model replaces
gpt-4.1-mini; prompts and parameters are unchanged), accessed through Vertex AI (location `global`) or the Gemini
batch API.

Paths below use `$P` (project root on the cluster: `$P/causaltrace` = this repo, `$P/data` = data) and `$D` (the
user's data directory, `$P = $D/projects/anlp`). Final phase 1 labels: 2,079 sites at K=6 in
[`results/phase1/labels/`](../results/phase1/labels/).

## Layout

| Path (Babel) | What |
|---|---|
| `$P` | project root (`$D/projects/anlp`, where `$D` is the user's data directory; never `$HOME`) |
| `$P/env.sh` | conda `dr_agent`, every cache under `/data/user_data` (HF, vLLM, Triton, inductor), loads keys |
| `$D/secrets/causaltrace.env` | API keys (SERPER, S2, JINA, GEMINI) + `GOOGLE_APPLICATION_CREDENTIALS`, mode 600, outside the repo |
| `$D/secrets/gcp_adc.json` | Google Application Default Credentials (user login made on the Mac with `gcloud auth application-default login`), mode 600 |
| `$P/envs/judge/` | venv over `dr_agent` (`--system-site-packages`) that adds `google-genai`; keeps `dr_agent` itself unchanged |
| `$P/causaltrace/` | this repo (synced from the Mac with `scripts/sync_to_babel.sh`) |
| `$P/data/queries.jsonl` | 300 questions: 6 domains × 50 (Business & Economics dropped), 80/20 survey-grouped split, `pilot` flag |
| `$P/data/runs/<qid>/attempts/<run>__attempt<n>.json` | every attempt of every run, never overwritten |
| `$P/data/runs/<qid>/index.json` | run → final attempt pointer |
| `$P/data/runs/<qid>/{sites.jsonl,prefixes/,query_status.json}` | sites, exact prefix strings, base outcome |
| `$P/data/cache/tools/<tool>/<h2>/<sha>.json` | tool cache, one file per key, atomic writes |
| `$P/data/manifests/`, `$P/data/code_snapshots/` | manifest per batch, plus a tarball of the exact code it ran |
| `$P/data/scores/{rubric,claims,pairs}/` | judge outputs (raw requests/responses) and pairwise values |
| `$P/data/labels/` | one row per site (versioned parquet, plus a `LATEST_*.json` pointer) |
| `$P/data/reports/` | pilot reports, replay check |
| `$P/data/logs/` | jsonl event logs per batch, console logs, slurm logs |

## Status (2026-11-30)

- Pilot generation: **done**. 10 queries (1 skipped: base made only 2 tool calls), 55 sites, 541 runs, all final
  attempts ok. The blocking check passes.
- Partial labels (T4, T5, T7 with sham controls) are in `labels/` with tag `pairs_v1_nojudge`.
- Gemini judge: switched from the AI Studio key (free tier, 20 requests/day) to Vertex AI on `<gcp-project>`.
  `gemini-3.8-flash` is only served at location `global` for this project (`us-central1` returns 404).
- Pilot scoring: **done** (2026-11-30). Judge 542/542 rubric + 542/542 claims ok. Labels
  `labels/sites__pilot__rubric_v1_gemini38flash__claims_v1_gemini38flash__pairs_v1__2026-11-30T214343.parquet`,
  report `reports/pilot_report__2026-11-30T214348.md` (local copies in `reports_pilot/`). Sham calibration passes
  (1.8% ≤ 10%); influential 10.9%; the cited-source signal check misses its target (8.1% vs ≥30%).
- Pilot extended to **K=8** per arm (2026-12-01): 532 new runs (keep/delete/sham 5..8), 1074/1074 runs ok,
  prefixes unchanged (78 files before/after). Judge 1074/1074. Labels tag `pairs_v1_k8`
  (`labels/sites__pilot__..._pairs_v1_k8__2026-12-01T230954.parquet`), report `reports/pilot_report__2026-12-01T231112.md`.
  Influential 29.1% (K=4: 10.9%); cited-source check 32.4% (target ≥30%, passes); sham 10.9% (target ≤10%,
  marginal; the OR of two tests at α=.05 has ≈10% nominal false-positive rate).
- **Full run (2026-12-01/02)**, sized for a ~$150 judge budget: all 290 non-pilot queries, K=6 keep/delete, no
  sham, site caps unchanged. Judge = Gemini Developer API **Batch Mode** (same model + requests, 50% price), checked
  against the online judge on 50 pilot runs (`reports/judge_equiv__2026-12-02T014856.json`: batch-vs-ref ≈ online-vs-ref).
  K=6 check on the pilot (`pairs_v1_k6`): influential 21.8%, sham 5.5%; per-site T1/T2/T4/T5/T7 correlate
  0.89–0.99 with the K=8 values.
- Incident 2026-12-01 22:40 → 12-02 10:00 EST: the MCP servers' diskcache (shared on NFS; `--no-cache` does not
  disable it) got corrupted, so every tool call failed. No bad data (our tool cache never stores errors; affected runs
  timed out and were retried). Fix: `MCP_CACHE_DIR=/tmp/m$SLURM_JOB_ID` (node-local, per job).
- Pilot K=8 jobs: `slurm/pilot_k8_preempt.sbatch` (generation; also submitted to dei-group, first to start wins,
  lock in `data/locks/`), `slurm/pilot_k8_score.sbatch` (completeness gate -> judge -> score gate -> labels -> report).
  `CT_LABEL_MAX_K=<k>` recomputes labels from the first k runs per arm (use a new `CT_PAIRS_TAG`).

## Resume: Gemini scoring for the pilot (on a fresh compute node)

```bash
# 1 GPU is enough (only the labels stage uses it; the judge stage is network-bound)
srun --partition=dei-group --qos=dei_group_qos --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=08:00:00 --pty bash
cd $P && source env.sh
envs/judge/bin/python -u causaltrace/scripts/run_scoring.py --stage judge --pilot --concurrency 32  # rubric + claims, resumable
python -u causaltrace/scripts/run_scoring.py --stage labels --pilot   # T1..T7, permutation p-values, sham-as-B
python -u causaltrace/scripts/pilot_report.py                         # -> data/reports/pilot_report__*.{md,json}
```

Or, inside an existing allocation: `JOBID=<job> bash causaltrace/slurm/pilot_scoring_chain.sh` (judge -> labels -> report).
The first ~8 min of a judge run are spent importing the dr_agent stack over NFS (no output yet); that is normal.
If the Google login expires: rerun `gcloud auth application-default login` on the Mac and copy the file to `secrets/gcp_adc.json`.

## Generation (servers + harness)

Interactive setup (what the pilot used):
- tmux `ct` with one pane per service:
  - vLLM DR-Tulu-8B on GPU0 (:30001)
  - vLLM Qwen3-8B on GPU1 (:30002)
  - MCP `--no-cache` (:8000)
  - experiments
- Extra DR Tulu replicas: `sbatch causaltrace/slurm/tulu_replicas.sbatch` (preempt partition, 4×A6000). The harness
  discovers them through `data/replicas/*.json` and stops using them if they go unhealthy.
- Launch: `CT_RUNS_PER_JOB=400 CT_QUERIES_IN_FLIGHT=10 CT_PER_REPLICA=24 python -u causaltrace/scripts/run_generation.py --pilot`

Full run (what was used, 2026-12-01): `slurm/full_gen.sbatch`, one job per shard (6 shards), each submitted to
dei-group and preempt under one job name (first to start cancels its siblings; lock in `data/locks/`):
`ssh babel "sbatch --job-name=ct_full_s03 -p preempt -q preempt_qos --gres=gpu:2 --constraint='VRAM_48GB|VRAM_80GB|VRAM_96GB' --export=ALL,CT_SYNC_TOKEN=<tok>,CT_SHARD=3,CT_NS=6" < slurm/full_gen.sbatch`.
Helper jobs (`CT_SHARD=X,CT_STEAL=2+5`) take not-yet-started shards' queries from the back; query locks
(`data/locks/q/<query_id>`) make sure no query runs twice at once. Global API rates are split across `CT_RATE_JOBS`.
Judge: `slurm/full_judge.sbatch` (CPU, `--stage judge --loop`, batch store `data/judge_batch/main`).
Progress: `python causaltrace/scripts/full_progress.py`.
Labels: 12 shards of `slurm/labels.sbatch` (`CT_LABEL_MAX_K=6 CT_PAIRS_TAG=pairs_v1_k6 CT_LABEL_ARGS="--shard i --num-shards 12"`),
then `python causaltrace/scripts/merge_labels.py --scope all --num-shards 12` (same env).

## Notes and deviations (all also in each manifest's `decisions_log`)

- `dataset_name=researchqa`; tools follow the DR Tulu eval setup (`snippet_search`=S2, `google_search`=Serper.dev,
  browse = Jina + Qwen3-8B reader).
- Stock DR Tulu turns S2 429 responses into "No results found" and swallows Jina errors. The harness retries these
  and never caches them. S2 is limited to 0.5 req/s, and a 429 makes every caller back off.
- The browse step reproduces ChainedTool's documents and reader call, but with the question passed per call, which
  removes the shared-state race.
- Edit steps are search steps with ≥2 sources (spec 5.2). In the pilot every site was an S2 paper snippet, because
  DR Tulu almost never used google_search on ResearchQA.
- Greedy replay: the tool-call sequence did not match exactly. The runs diverged at a near-tie after 142 identical
  tokens, because vLLM's bf16 prefill and decode numerics differ. See `data/reports/replay_check/NOTE.json`.
- Cache-miss rate is about 97%: continuations at T=1.0 almost always issue new queries.
