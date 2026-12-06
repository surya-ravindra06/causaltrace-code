#!/usr/bin/env bash
# Full-run judge (CPU only): Gemini API Batch Mode, loops while ct_full_sNN generation jobs exist, then until a pass
# adds nothing. Restart-safe: batch store DATA/judge_batch/main replays finished results and re-attaches in-flight
# batches, and runs that already have score files are skipped.
#   ssh babel "sbatch --export=ALL,CT_SYNC_TOKEN=<tok>" < slurm/full_judge.sbatch
#SBATCH --job-name=ct_full_judge
#SBATCH --partition=dei-group
#SBATCH --qos=dei_group_qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
echo "[judge] job $SLURM_JOB_ID node $(hostname) start $(date -u)"
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[judge] code sync token mismatch"; exit 4; }
export CT_JUDGE_PROVIDER=gemini-batch CT_BATCH_STORE=main CT_K=6
$P/envs/judge/bin/python -u causaltrace/scripts/run_scoring.py --stage judge --loop --loop-sleep 600 --concurrency 100000
echo "[judge] exit $? $(date -u)"
