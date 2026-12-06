#!/usr/bin/env bash
# Full run generation, one shard per job (2026-12-01): 290 non-pilot queries, K=6 keep/delete, no sham.
# Each shard is submitted several times (preempt A6000, preempt L40S, dei-group A6000) under ONE job name
# (ct_full_sNN); whichever copy starts first cancels its pending siblings and holds a lock, so a shard never runs twice.
# Requeue-safe and resumable (finished runs are skipped; attempt/index writes are atomic; logs per restart).
#   ssh babel "sbatch --job-name=ct_full_s03 -p preempt -q preempt_qos --gres=gpu:L40S:2 \
#     --export=ALL,CT_SYNC_TOKEN=<tok>,CT_SHARD=3,CT_NS=6" < slurm/full_gen.sbatch
#SBATCH --job-name=ct_full
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
: "${CT_SHARD:?}" "${CT_NS:?}"
echo "[full] job $SLURM_JOB_ID name $SLURM_JOB_NAME partition $SLURM_JOB_PARTITION restart ${SLURM_RESTART_COUNT:-0} node $(hostname) gpus $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ',') start $(date -u)"
scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true   # drop not-yet-started siblings
LOCK=$P/data/locks/$SLURM_JOB_NAME; mkdir -p "$P/data/locks"
if ! mkdir "$LOCK" 2>/dev/null; then
  OWNER=$(cat "$LOCK/job" 2>/dev/null)
  if [ -n "$OWNER" ] && [ "$OWNER" != "$SLURM_JOB_ID" ] && squeue -h -j "$OWNER" -t RUNNING 2>/dev/null | grep -q .; then
    echo "[full] job $OWNER already holds the lock and is running -> exiting"; exit 0
  fi
  echo "[full] taking over stale lock (owner=${OWNER:-none})"
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
for i in $(seq 1 360); do
  [ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] && break; sleep 10
done
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[full] code sync token never matched"; exit 4; }
echo "[full] code synced: $(cat causaltrace/GIT_INFO.json | tr -d '\n' | cut -c1-200)"
# helper jobs (2026-12-02): CT_SHARD=X CT_STEAL=2+5 ("+": sbatch --export splits on commas) -> take those shards' queries from the back (query locks).
# CT_RATE_JOBS = how many generation jobs may run at once (tool rate limits are split by it; default CT_NS)
if [ -n "${CT_STEAL:-}" ]; then ARGS="--steal-from ${CT_STEAL//+/,} --num-shards ${CT_NS} ${CT_GUARD:+--steal-guard ${CT_GUARD//+/,}}"; else ARGS="--shard ${CT_SHARD} --num-shards ${CT_NS}"; fi
export CT_K=6 CT_N_JOBS=${CT_RATE_JOBS:-$CT_NS} CT_GEN_ARGS="$ARGS" \
       CT_RUNS_PER_JOB=400 CT_QUERIES_IN_FLIGHT=10 CT_PER_REPLICA=24
# run a node-local copy: bash reads scripts lazily, and a sync replacing the NFS file mid-run ends it (seen 2026-12-01)
GEN_LOCAL=$(mktemp /tmp/ct_gen_shard_${SLURM_JOB_ID}_XXXX.sh); cp causaltrace/slurm/gen_shard.sbatch "$GEN_LOCAL"
bash "$GEN_LOCAL"
rc=$?
rm -f "$GEN_LOCAL"
echo "[full] gen exit $rc $(date -u)"
rm -rf "$LOCK"
echo "[full] DONE shard $CT_SHARD"
