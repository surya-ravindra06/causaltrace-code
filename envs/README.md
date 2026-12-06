# Environments

All runs used Python 3.10.22 on NVIDIA RTX A6000 GPUs (48 GB; some jobs on 80/96 GB GPUs), CUDA 12.x.

| Environment | File | Used for |
|---|---|---|
| conda `dr_agent` | [`requirements-dr_agent.txt`](requirements-dr_agent.txt) | DR Tulu agent + MCP tool server, vLLM serving (DR-Tulu-8B, Qwen3-8B), generation, claim/NLI/embedding metrics, labels, grounding |
| venv `judge` | [`requirements-judge.txt`](requirements-judge.txt) | Gemini rubric/claims judge (`google-genai`), layered on `dr_agent` with `--system-site-packages` |
| venv `train` | [`requirements-train.txt`](requirements-train.txt) | explainer training, DPO (TRL + PEFT), analysis scripts, figures |
| shell | [`env.sh.example`](env.sh.example) | paths, caches, API keys; `source` it before anything else |

The files are `pip freeze` output taken from the cluster after the experiments, so they pin exactly what ran.

## Setup sketch

```bash
# 1) DR Tulu agent stack at the pinned commit
git clone https://github.com/rlresearch/dr-tulu.git $D/projects/dr_agents/dr-tulu
git -C $D/projects/dr_agents/dr-tulu checkout 9d7b0371c085e9311ddec483ed39768c0bd9fe99
conda create -n dr_agent python=3.10.22 && conda activate dr_agent
pip install -r envs/requirements-dr_agent.txt          # includes `-e .../dr-tulu/agent`

# 2) judge overlay
python -m venv --system-site-packages $P/envs/judge && $P/envs/judge/bin/pip install -r envs/requirements-judge.txt

# 3) training / analysis env
python -m venv $P/envs/train && $P/envs/train/bin/pip install -r envs/requirements-train.txt
```

Only the figure and summary scripts are needed to reproduce the paper's numbers from [`results/`](../results/):
they need `numpy pandas scipy scikit-learn matplotlib pyarrow` (any recent versions).
