#!/bin/bash
# DeepSeek V4 Pro on one H200 node (8 GPUs, tensor parallel 8).
# Submit from the repo root, giving the experiment config as the argument:
#     sbatch --time=04:00:00 serving/jobs/deepseek-v4-pro.sbatch config/experiments/smoke.yaml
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
TP_SIZE=8
EXPERIMENT=${1:?usage: sbatch serving/jobs/deepseek-v4-pro.sbatch <experiment.yaml>}
HEALTH_TIMEOUT_MIN=90          # loading ~865 GB from scratch can take a while
CONCURRENCY=32                 # games played at the same time
# TODO(confirm) against the model card / vLLM docs for V4 at the first smoke test.
VLLM_EXTRA_ARGS="--max-model-len 32768 --trust-remote-code"

source serving/serve_and_run.sh
