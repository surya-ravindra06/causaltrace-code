#!/usr/bin/env bash
# Pilot extension K=4 -> K=8 on the preempt partition (2026-12-01). Self-contained: own vLLM servers + MCP
# (via gen_shard.sbatch). Requeue-safe: generation is resumable, attempt/index writes are atomic, logs per restart.
# Waits until the code sync token matches (so it never runs stale code), then generates keep/delete/sham 5..8.
#   ssh babel "sbatch --export=ALL,CT_SYNC_TOKEN=<tok>[,CT_REPLICA_JOB=<id>]" < slurm/pilot_k8_preempt.sbatch
# The same script may be submitted twice (preempt + dei-group via -p/-q overrides): whichever starts first cancels
# the pending sibling (same job name) and holds a lock, so two copies can never generate concurrently.
#SBATCH --job-name=ct_k8_gen
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
echo "[k8] job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION restart ${SLURM_RESTART_COUNT:-0} node $(hostname) start $(date -u)"
scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true   # drop the not-yet-started sibling
LOCK=$P/data/locks/$SLURM_JOB_NAME; mkdir -p "$P/data/locks"
if ! mkdir "$LOCK" 2>/dev/null; then
  OWNER=$(cat "$LOCK/job" 2>/dev/null)
  if [ -n "$OWNER" ] && [ "$OWNER" != "$SLURM_JOB_ID" ] && squeue -h -j "$OWNER" -t RUNNING 2>/dev/null | grep -q .; then
    echo "[k8] job $OWNER already holds the lock and is running -> exiting"; exit 0
  fi
  echo "[k8] taking over stale lock (owner=${OWNER:-none})"
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
for i in $(seq 1 360); do
  [ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] && break; sleep 10
done
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[k8] code sync token never matched"; exit 4; }
echo "[k8] code synced: $(cat causaltrace/GIT_INFO.json | tr -d '\n' | cut -c1-200)"
echo "[k8] prefix_files_before=$(find data/runs -path '*/prefixes/*.txt' | wc -l)"
export CT_CANCEL_REPLICAS=1 CT_K=8 CT_GEN_ARGS=--pilot CT_RUNS_PER_JOB=400 CT_QUERIES_IN_FLIGHT=10 CT_PER_REPLICA=24
bash causaltrace/slurm/gen_shard.sbatch
echo "[k8] gen exit $? $(date -u)"
echo "[k8] prefix_files_after=$(find data/runs -path '*/prefixes/*.txt' | wc -l) (must equal before)"
rm -rf "$LOCK"
echo "[k8] DONE"
