#!/usr/bin/env bash
# Phase 2 generic single-GPU step (explainer training, DPO training, candidate scoring, grounding).
#   ssh babel "sbatch --job-name=ct_p2_ex_f0 -p dei-group -q dei_group_qos --gres=gpu:A6000:1 --export=ALL,\
#     CT_SYNC_TOKEN=<tok>,CT_ENV=train,CT_CMD='train_explainer.py --holdout fold:0'" < slurm/p2_gpu.sbatch
# CT_ENV: train ($P/envs/train) | dr_agent (env.sh default) | judge ($P/envs/judge). CT_CMD: script under
# causaltrace/scripts + args. Sibling copies (dei + preempt) share a job name: first to start cancels the rest.
#SBATCH --job-name=ct_p2
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
: "${CT_CMD:?}"
echo "[p2] job $SLURM_JOB_ID $SLURM_JOB_NAME partition $SLURM_JOB_PARTITION restart ${SLURM_RESTART_COUNT:-0} node $(hostname) gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ',') start $(date -u)"
scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true
LOCK=$P/data/locks/$SLURM_JOB_NAME; mkdir -p "$P/data/locks"
if ! mkdir "$LOCK" 2>/dev/null; then
  OWNER=$(cat "$LOCK/job" 2>/dev/null)
  if [ -n "$OWNER" ] && [ "$OWNER" != "$SLURM_JOB_ID" ] && squeue -h -j "$OWNER" -t RUNNING 2>/dev/null | grep -q .; then
    echo "[p2] job $OWNER already holds the lock and is running -> exiting"; exit 0
  fi
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[p2] code sync token mismatch"; exit 4; }
case "${CT_ENV:-train}" in
  train) PY=$P/envs/train/bin/python ;;
  judge) PY=$P/envs/judge/bin/python ;;
  *) PY=python ;;
esac
echo "[p2] $PY causaltrace/scripts/$CT_CMD"
eval "$PY -u causaltrace/scripts/$CT_CMD"
rc=$?
echo "[p2] exit $rc $(date -u)"
rm -rf "$LOCK"
[ $rc = 0 ] && echo "[p2] DONE $SLURM_JOB_NAME"
exit $rc
