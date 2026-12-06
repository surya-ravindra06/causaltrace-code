#!/usr/bin/env bash
# Pilot scoring chain run inside an existing allocation: judge (Vertex Gemini, judge overlay env) -> labels (GPU) -> report.
# Usage: JOBID=<slurm job> bash causaltrace/slurm/pilot_scoring_chain.sh
set -uo pipefail
cd "${CT_ROOT:?set CT_ROOT}" && source env.sh >/dev/null 2>&1
TS=$(date -u +%Y-%m-%dT%H%M%S); L=data/logs/scoring_pilot__$TS; mkdir -p data/logs
echo "[chain] judge start $(date -u)" | tee -a $L.chain.log
CUDA_VISIBLE_DEVICES= envs/judge/bin/python -u -W ignore causaltrace/scripts/run_scoring.py --stage judge --pilot \
  --concurrency ${CT_JUDGE_CONCURRENCY:-32} > $L.judge.log 2>&1
echo "[chain] judge exit $? $(date -u)" | tee -a $L.chain.log
srun --jobid=$JOBID --overlap --ntasks=1 --gres=gpu:1 --cpus-per-task=4 bash -c \
  "cd "${CT_ROOT:?set CT_ROOT}" && source env.sh >/dev/null 2>&1 && python -u causaltrace/scripts/run_scoring.py --stage labels --pilot" \
  > $L.labels.log 2>&1 </dev/null
echo "[chain] labels exit $? $(date -u)" | tee -a $L.chain.log
python -u causaltrace/scripts/pilot_report.py > $L.report.log 2>&1
echo "[chain] report exit $? $(date -u)" | tee -a $L.chain.log
echo "[chain] DONE" | tee -a $L.chain.log
