#!/usr/bin/env bash
# Pilot K=8 scoring (2026-12-01): completeness gate -> Gemini judge (Vertex; new runs only, existing scores skipped)
# -> labels (tag pairs_v1_k8) -> pilot report. Preempt + requeue-safe (judge resumable; pair files write-once).
#   ssh babel "sbatch --export=ALL,CT_SYNC_TOKEN=<tok>" < slurm/pilot_k8_score.sbatch
#SBATCH --job-name=ct_k8_score
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
echo "[k8score] job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION restart ${SLURM_RESTART_COUNT:-0} node $(hostname) start $(date -u)"
scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true   # drop the not-yet-started sibling
LOCK=$P/data/locks/$SLURM_JOB_NAME; mkdir -p "$P/data/locks"
if ! mkdir "$LOCK" 2>/dev/null; then
  OWNER=$(cat "$LOCK/job" 2>/dev/null)
  if [ -n "$OWNER" ] && [ "$OWNER" != "$SLURM_JOB_ID" ] && squeue -h -j "$OWNER" -t RUNNING 2>/dev/null | grep -q .; then
    echo "[k8score] job $OWNER already holds the lock and is running -> exiting"; exit 0
  fi
  echo "[k8score] taking over stale lock (owner=${OWNER:-none})"
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[k8score] stale code (sync token mismatch)"; exit 4; }
export CT_K=8 CT_PAIRS_TAG=pairs_v1_k8
CUDA_VISIBLE_DEVICES= python -u causaltrace/scripts/check_pilot_complete.py || { echo "[k8score] INCOMPLETE -> not scoring"; exit 5; }
for try in 1 2; do
  CUDA_VISIBLE_DEVICES= envs/judge/bin/python -u -W ignore causaltrace/scripts/run_scoring.py --stage judge --pilot --concurrency 32
  echo "[k8score] judge try $try exit $? $(date -u)"
  CUDA_VISIBLE_DEVICES= python -u causaltrace/scripts/check_pilot_complete.py --scores && break
  [ $try = 2 ] && { echo "[k8score] judge scores incomplete after 2 tries -> not labelling"; exit 6; }
done
python -u causaltrace/scripts/run_scoring.py --stage labels --pilot
echo "[k8score] labels exit $? $(date -u)"
python -u causaltrace/scripts/pilot_report.py
echo "[k8score] report exit $? $(date -u)"
rm -rf "$LOCK"
echo "[k8score] DONE"
