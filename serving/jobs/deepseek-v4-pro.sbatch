#!/bin/bash
# DeepSeek V4 Pro on one H200 node (8 GPUs).
# Submit from the repo root, giving the experiment config as the argument:
#     sbatch --time=06:00:00 serving/jobs/deepseek-v4-pro.sbatch config/experiments/smoke.yaml
#     sbatch serving/jobs/deepseek-v4-pro.sbatch config/experiments/pilot.yaml
# Options on the sbatch command line (like --time) override the #SBATCH lines below;
# a shorter --time usually starts sooner.
#SBATCH --job-name=ipd-deepseek-v4-pro
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gpus=h200:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=1500G
#SBATCH --time=2-00:00:00
#SBATCH --output=serving/logs/%x_%j.out

MODEL_KEY=deepseek-v4-pro
EXPERIMENT=${1:?usage: sbatch serving/jobs/deepseek-v4-pro.sbatch <experiment.yaml>}
HEALTH_TIMEOUT_MIN=90          # loading ~0.9 TB from scratch can take a while
CONCURRENCY=32                 # games played at the same time

# Layout from the vLLM DeepSeek-V4 recipe for H200: data parallel 8 + expert parallel
# (each GPU holds the attention layers; the experts are spread over all 8 GPUs).
TP_SIZE=1
# max-model-len: prompt (<5k tokens at round 50) + max_tokens 32768 (thinking on), with margin.
VLLM_EXTRA_ARGS="--data-parallel-size 8 --enable-expert-parallel \
  --max-model-len 49152 --kv-cache-dtype fp8 --trust-remote-code \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4"

source serving/serve_and_run.sh
