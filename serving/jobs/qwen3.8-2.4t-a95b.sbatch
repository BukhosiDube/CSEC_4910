#!/bin/bash
# Qwen3.8-2.4T-A95B (FP8, ~2.5 TB) across TWO B200 nodes (16 GPUs, tensor parallel 16).
# 16 GPUs is exactly the per-user limit on gpu_b200, so no other B200 job can run alongside.
# Submit from the repo root, giving the experiment config as the argument:
#     sbatch --time=06:00:00 serving/jobs/qwen3.8-2.4t-a95b.sbatch config/experiments/smoke.yaml
#     sbatch serving/jobs/qwen3.8-2.4t-a95b.sbatch config/experiments/pilot.yaml
# UNTESTED until its first smoke test: the vLLM recipe only covers this model on 4x8 H200,
# and this is our first 2-node job. Logs: serving/logs/ipd-qwen3.8-2.4t-a95b_<job>.out,
# qwen3.8-2.4t-a95b_<job>.vllm.log (head node) and ...rank1.vllm.log (second node).
#SBATCH --job-name=ipd-qwen3.8-2.4t-a95b
#SBATCH --partition=gpu_b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --output=serving/logs/%x_%j.out

EXPERIMENT=${1:?usage: sbatch serving/jobs/qwen3.8-2.4t-a95b.sbatch <experiment.yaml>}

source serving/models/qwen3.8-2.4t-a95b.sh   # vLLM settings
source serving/serve_and_run.sh
