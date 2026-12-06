#!/usr/bin/env bash
# One generation shard per array task. On the node: vLLM DR-Tulu-8B (GPU0), vLLM Qwen3-8B browse helper (GPU1),
# MCP tool server on localhost; free ports + health checks; resumable (finished runs are skipped).
# Submit (from a compute node or via sbatch on the login node):
#   sbatch --array=0-19%10 --export=ALL,CT_N_SHARDS=20,CT_N_JOBS=10 slurm/gen_shard.sbatch
#SBATCH --job-name=ct_gen
#SBATCH --partition=dei-group
#SBATCH --qos=dei_group_qos
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=data/logs/slurm/%x_%A_%a.out
set -euo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
SHARD=${SLURM_ARRAY_TASK_ID:-0}; NS=${CT_N_SHARDS:-1}
LOGD=$P/data/logs/slurm/${SLURM_JOB_ID}_restart${SLURM_RESTART_COUNT:-0}; mkdir -p "$LOGD"  # never overwrite logs on requeue
free_port() { python - <<'PY'
import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()
PY
}
P1=$(free_port); P2=$(free_port); PM=$(free_port)
export CT_SEARCH_URL=http://localhost:$P1/v1 CT_BROWSE_URL=http://localhost:$P2/v1 CT_MCP_PORT=$PM
echo "shard $SHARD/$NS node $(hostname) ports vllm=$P1,$P2 mcp=$PM"
CUDA_VISIBLE_DEVICES=0 vllm serve rl-research/DR-Tulu-8B --revision 80181f15805fe8532efe24ec233717678fd66588 \
  --dtype auto --port $P1 --max-model-len 40960 --gpu-memory-utilization 0.90 > "$LOGD/vllm_tulu.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --dtype auto --port $P2 --max-model-len 40960 --gpu-memory-utilization 0.90 > "$LOGD/vllm_qwen.log" 2>&1 &
(cd "$DR_TULU_AGENT_DIR" && MCP_CACHE_DIR=/tmp/m$SLURM_JOB_ID python -m dr_agent.mcp_backend.main --port $PM --no-cache \
  > "$LOGD/mcp.log" 2>&1) &
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
for i in $(seq 1 360); do  # up to 60 min: several shards loading weights from NFS at once is slow
  a=$(curl -s -m 3 localhost:$P1/v1/models | grep -c DR-Tulu || true)
  b=$(curl -s -m 3 localhost:$P2/v1/models | grep -c Qwen3-8B || true)
  c=$(curl -s -m 3 -o /dev/null -w "%{http_code}" localhost:$PM/mcp || true)
  [ "$a" -ge 1 ] && [ "$b" -ge 1 ] && [ "$c" != "000" ] && break; sleep 10
done
[ "$a" -ge 1 ] && [ "$b" -ge 1 ] && [ "$c" != "000" ] || { echo "services failed health check"; exit 3; }
# CT_GEN_ARGS overrides the shard selection (e.g. CT_GEN_ARGS=--pilot for the pilot extension)
python -u causaltrace/scripts/run_generation.py ${CT_GEN_ARGS:---shard "$SHARD" --num-shards "$NS"}
# release helper replicas once generation is finished: CT_REPLICA_JOB=<id> or CT_CANCEL_REPLICAS=1 (by job name)
[ -n "${CT_REPLICA_JOB:-}" ] && scancel "$CT_REPLICA_JOB" || true
[ "${CT_CANCEL_REPLICAS:-0}" = 1 ] && scancel -u "$USER" --name=ct_tulu_rep || true
