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
# vLLM's own wait for the engine to be ready (default 600 s) is shorter than this model's
# start-up: Bouchet job 30666941 (2026-10-26) loaded, sized its KV cache, then spent ~14 min
# compiling kernels, and the API server gave up at 10 min. Set above every HEALTH_TIMEOUT_MIN
# (90-120 min), so the job's own limit is the only one that applies.
export VLLM_ENGINE_READY_TIMEOUT_S=7200
# max-model-len: prompt (<5k tokens at round 50) + max_tokens 32768 (thinking on), with margin.
#
# Memory (Bouchet job 30158459, 2026-10-24): the weights take 122.9 of each H200's 139.8 GiB
# (attention layers are copied onto every GPU). With vLLM's defaults (budget 90% = 125.8 GiB,
# warm-up batch of 8192 tokens) the warm-up ran out of memory. Our load is small: 32 games
# over 8 GPUs = ~4 conversations per GPU. So: budget 95% (~10 GiB of room beyond the
# weights), warm-up/step batch 2048 tokens (a round-50 prompt is read in 3 chunks), and at
# most 16 conversations per GPU. These only affect scheduling, not what the model generates.
VLLM_EXTRA_ARGS="--data-parallel-size 8 --enable-expert-parallel \
  --max-model-len 49152 --kv-cache-dtype fp8 --trust-remote-code \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --gpu-memory-utilization 0.95 --max-num-batched-tokens 2048 --max-num-seqs 16"
