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

MODEL_KEY=qwen3.8-2.4t-a95b
EXPERIMENT=${1:?usage: sbatch serving/jobs/qwen3.8-2.4t-a95b.sbatch <experiment.yaml>}
HEALTH_TIMEOUT_MIN=150          # loading ~2.5 TB from scratch onto 2 nodes takes a while
CONCURRENCY=32
TP_SIZE=16                      # one copy of the model split over all 16 GPUs (recipe: TP16)

# Recipe known issue: engine startup can time out on this model.
export VLLM_ENGINE_READY_TIMEOUT_S=3600
# Prints which network the GPUs use between nodes: want "NET/IB" (InfiniBand), not "NET/Socket".
export NCCL_DEBUG=INFO
# max-model-len: prompt (<5k tokens at round 50) + max_tokens 32768 (thinking on), with margin.
VLLM_EXTRA_ARGS="--max-model-len 49152 --kv-cache-dtype fp8 --reasoning-parser qwen3"

source serving/serve_and_run.sh
