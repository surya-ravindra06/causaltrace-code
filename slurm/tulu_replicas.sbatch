#!/usr/bin/env bash
# Extra DR-Tulu-8B vLLM replicas (one per GPU), identical serve args to the main server.
# Publishes {"urls": [...]} to $P/data/replicas/<jobid>.json once healthy; the generation harness picks them up
# automatically (and drops them when unhealthy, e.g. after preemption). Requeue-safe.
#   sbatch slurm/tulu_replicas.sbatch
#SBATCH --job-name=ct_tulu_rep
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:A6000:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=data/logs/slurm/%x_%j.out
set -uo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
NGPU=$(nvidia-smi -L | wc -l)
HOST=$(hostname)
REPF=$P/data/replicas/${SLURM_JOB_ID}.json
LOGD=$P/data/logs/slurm/replicas_${SLURM_JOB_ID}_restart${SLURM_RESTART_COUNT:-0}
mkdir -p "$LOGD" "$P/data/replicas"
cleanup() { rm -f "$REPF"; kill $(jobs -p) 2>/dev/null; }
trap cleanup EXIT TERM
URLS=()
for g in $(seq 0 $((NGPU-1))); do
  port=$(python - <<'PY'
import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()
PY
)
  CUDA_VISIBLE_DEVICES=$g vllm serve rl-research/DR-Tulu-8B --revision 80181f15805fe8532efe24ec233717678fd66588 \
    --dtype auto --host 0.0.0.0 --port $port --max-model-len 40960 --gpu-memory-utilization 0.90 \
    > "$LOGD/vllm_gpu${g}_${port}.log" 2>&1 &
  URLS+=("http://${HOST}:${port}/v1")
done
echo "node $HOST gpus $NGPU urls ${URLS[*]}"
for i in $(seq 1 90); do
  up=0; for u in "${URLS[@]}"; do curl -s -m 3 "$u/models" | grep -q DR-Tulu && up=$((up+1)); done
  [ $up -eq ${#URLS[@]} ] && break; sleep 10
done
python - "$REPF" "${URLS[@]}" <<'PY'
import json, sys, os, datetime
f, urls = sys.argv[1], sys.argv[2:]
tmp = f + ".tmp"
json.dump({"urls": urls, "job": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename,
           "restart": os.environ.get("SLURM_RESTART_COUNT", "0"),
           "created": datetime.datetime.now(datetime.timezone.utc).isoformat()}, open(tmp, "w"))
os.replace(tmp, f)
PY
echo "published $REPF ($up/${#URLS[@]} healthy)"
wait
