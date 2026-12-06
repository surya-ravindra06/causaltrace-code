#!/usr/bin/env bash
# Phase 2 (2026-12-04): base-only DR Tulu runs on a query set, for one SYSTEM (released model or a DPO model).
# Same agent / services / decoding / tool cache as the deletion experiment; only the search-agent weights may differ
# (served under the same model name, so the workflow is untouched).
#   ssh babel "sbatch --job-name=ct_ev_base_0 -p dei-group -q dei_group_qos --gres=gpu:A6000:2 --export=ALL,\
#     CT_SYNC_TOKEN=<tok>,CT_QFILE=data/phase2/queries_test_mini.jsonl,CT_RUNS_DIR=eval/dr_tulu_released/runs,\
#     CT_SYSTEM=dr_tulu_released,CT_ROT=0,CT_NROT=2,CT_RATE_JOBS=4" < slurm/eval_gen.sbatch
# Optional: CT_TULU_MODEL=<merged weights dir> (default: released DR-Tulu-8B at the pinned revision).
# Sibling copies (dei + preempt) share one job name: the first to start cancels the others and holds a lock.
#SBATCH --job-name=ct_ev
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
: "${CT_QFILE:?}" "${CT_RUNS_DIR:?}" "${CT_SYSTEM:?}"
echo "[ev] job $SLURM_JOB_ID $SLURM_JOB_NAME partition $SLURM_JOB_PARTITION restart ${SLURM_RESTART_COUNT:-0} node $(hostname) gpus $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ',') start $(date -u)"
scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true
LOCK=$P/data/locks/$SLURM_JOB_NAME; mkdir -p "$P/data/locks"
if ! mkdir "$LOCK" 2>/dev/null; then
  OWNER=$(cat "$LOCK/job" 2>/dev/null)
  if [ -n "$OWNER" ] && [ "$OWNER" != "$SLURM_JOB_ID" ] && squeue -h -j "$OWNER" -t RUNNING 2>/dev/null | grep -q .; then
    echo "[ev] job $OWNER already holds the lock and is running -> exiting"; exit 0
  fi
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
[ "$(cat causaltrace/SYNC_TOKEN 2>/dev/null)" = "${CT_SYNC_TOKEN:-unset}" ] || { echo "[ev] code sync token mismatch"; exit 4; }
export CT_S2_RATE=${CT_S2_RATE:-0.85} CT_N_JOBS=${CT_RATE_JOBS:-1} CT_RUNS_PER_JOB=${CT_RUNS_PER_JOB:-16} \
       CT_QUERIES_IN_FLIGHT=${CT_QUERIES_IN_FLIGHT:-16} CT_PER_REPLICA=${CT_PER_REPLICA:-16}
MODEL=${CT_TULU_MODEL:-rl-research/DR-Tulu-8B}
REV=""; [ "$MODEL" = rl-research/DR-Tulu-8B ] && REV="--revision 80181f15805fe8532efe24ec233717678fd66588"
export CT_TULU_MODEL=$MODEL
LOGD=$P/data/logs/slurm/${SLURM_JOB_ID}_restart${SLURM_RESTART_COUNT:-0}; mkdir -p "$LOGD"
free_port() { python - <<'PY'
import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()
PY
}
P1=$(free_port); P2=$(free_port); PM=$(free_port)
export CT_SEARCH_URL=http://localhost:$P1/v1 CT_BROWSE_URL=http://localhost:$P2/v1 CT_MCP_PORT=$PM
echo "[ev] system $CT_SYSTEM model $MODEL runs_dir $CT_RUNS_DIR qfile $CT_QFILE rot ${CT_ROT:-0}/${CT_NROT:-1} s2_rate $CT_S2_RATE/$CT_N_JOBS ports $P1,$P2,$PM"
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" $REV --served-model-name rl-research/DR-Tulu-8B \
  --dtype auto --port $P1 --max-model-len 40960 --gpu-memory-utilization 0.90 > "$LOGD/vllm_tulu.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --dtype auto --port $P2 --max-model-len 40960 --gpu-memory-utilization 0.90 > "$LOGD/vllm_qwen.log" 2>&1 &
(cd "$DR_TULU_AGENT_DIR" && MCP_CACHE_DIR=/tmp/m$SLURM_JOB_ID python -m dr_agent.mcp_backend.main --port $PM --no-cache \
  > "$LOGD/mcp.log" 2>&1) &
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
for i in $(seq 1 360); do
  a=$(curl -s -m 3 localhost:$P1/v1/models | grep -c DR-Tulu || true)
  b=$(curl -s -m 3 localhost:$P2/v1/models | grep -c Qwen3-8B || true)
  c=$(curl -s -m 3 -o /dev/null -w "%{http_code}" localhost:$PM/mcp || true)
  [ "$a" -ge 1 ] && [ "$b" -ge 1 ] && [ "$c" != "000" ] && break; sleep 10
done
[ "$a" -ge 1 ] && [ "$b" -ge 1 ] && [ "$c" != "000" ] || { echo "[ev] services failed health check"; exit 3; }
if [ -n "${CT_P2_CMD:-}" ]; then  # same services, another phase 2 client (e.g. dpo_sample.py --sample ...)
  eval "python -u causaltrace/scripts/$CT_P2_CMD"
else
  python -u causaltrace/scripts/run_generation.py --queries-file "$CT_QFILE" --base-only \
    --rotate "${CT_ROT:-0}" --num-shards "${CT_NROT:-1}"
fi
echo "[ev] gen exit $? $(date -u)"
rm -rf "$LOCK"
echo "[ev] DONE $SLURM_JOB_NAME"
