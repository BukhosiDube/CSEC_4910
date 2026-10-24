#!/bin/bash
# How vLLM serves DeepSeek V4 Pro. Sourced by every cluster's job file for this model
# (serving/jobs/deepseek-v4-pro.sbatch on Bouchet, serving/jobs/delta/... on Delta), so
# both clusters serve it identically: change a setting here, not in a job file.
MODEL_KEY=deepseek-v4-pro
HEALTH_TIMEOUT_MIN=${HEALTH_TIMEOUT_MIN:-90}   # loading ~0.9 TB of weights can take a while
CONCURRENCY=32                 # games played at the same time

# Layout from the vLLM DeepSeek-V4 recipe for H200: data parallel 8 + expert parallel
# (each GPU holds the attention layers; the experts are spread over all 8 GPUs).
TP_SIZE=1
# max-model-len: prompt (<5k tokens at round 50) + max_tokens 32768 (thinking on), with margin.
VLLM_EXTRA_ARGS="--data-parallel-size 8 --enable-expert-parallel \
  --max-model-len 49152 --kv-cache-dtype fp8 --trust-remote-code \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4"
