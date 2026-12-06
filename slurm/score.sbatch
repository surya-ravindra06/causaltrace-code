#!/usr/bin/env bash
# Scoring job (separate, resumable): Gemini judge (rubric + claims), then NLI/embedding labels on 1 GPU.
#   sbatch [--export=ALL,CT_SCORE_ARGS=--pilot] slurm/score.sbatch
#SBATCH --job-name=ct_score
#SBATCH --partition=dei-group
#SBATCH --qos=dei_group_qos
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=data/logs/slurm/%x_%j.out
set -euo pipefail
source "${CT_ROOT:?set CT_ROOT to the project root (holds env.sh, causaltrace/, data/)}/env.sh"
cd "$P"
envs/judge/bin/python -u causaltrace/scripts/run_scoring.py --stage judge --concurrency 32 ${CT_SCORE_ARGS:-}  # Vertex Gemini via google-genai overlay env
python -u causaltrace/scripts/run_scoring.py --stage labels ${CT_SCORE_ARGS:-}
