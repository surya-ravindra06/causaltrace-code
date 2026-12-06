#!/usr/bin/env bash
# Labels stage on one GPU (NLI + embeddings). Requeue-safe: sites whose pairs file exists are reused, not recomputed.
# Tags/K via env, args via CT_LABEL_ARGS. Examples:
#   pilot at K=6 (check + training rows):
#     sbatch --job-name=ct_lab_pilot_k6 --export=ALL,CT_SYNC_TOKEN=<tok>,CT_LABEL_MAX_K=6,CT_PAIRS_TAG=pairs_v1_k6,CT_LABEL_ARGS=--pilot
#   full run, shard 2 of 4:
#     sbatch --job-name=ct_lab_s02 --export=ALL,CT_SYNC_TOKEN=<tok>,CT_LABEL_MAX_K=6,CT_PAIRS_TAG=pairs_v1_k6,CT_LABEL_ARGS="--shard 2 --num-shards 4"
#SBATCH --job-name=ct_labels
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
echo "[labels] job $SLURM_JOB_ID $SLURM_JOB_NAME partition $SLURM_JOB_PARTITION restart ${SLURM_RESTART_COUNT:-0} node $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ',') start $(date -u)"
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[labels] code sync token mismatch"; exit 4; }
echo "[labels] CT_LABEL_MAX_K=${CT_LABEL_MAX_K:-} CT_PAIRS_TAG=${CT_PAIRS_TAG:-} args=${CT_LABEL_ARGS:-}"
python -u causaltrace/scripts/run_scoring.py --stage labels ${CT_LABEL_ARGS:-}
echo "[labels] exit $? $(date -u)"
