#!/bin/bash
# How vLLM serves Qwen3.8-2.4T-A95B (FP8, ~2.5 TB). Sourced by this model's job file(s):
# change a setting here, not in a job file.
MODEL_KEY=qwen3.8-2.4t-a95b
HEALTH_TIMEOUT_MIN=${HEALTH_TIMEOUT_MIN:-150}  # loading ~2.5 TB onto 2 nodes takes a while
CONCURRENCY=32
TP_SIZE=16                      # one copy of the model split over all 16 GPUs (recipe: TP16)

# Recipe known issue: engine startup can time out on this model.
export VLLM_ENGINE_READY_TIMEOUT_S=3600
# Prints which network the GPUs use between nodes: want "NET/IB" (InfiniBand), not "NET/Socket".
export NCCL_DEBUG=INFO
# max-model-len: prompt (<5k tokens at round 50) + max_tokens 32768 (thinking on), with margin.
VLLM_EXTRA_ARGS="--max-model-len 49152 --kv-cache-dtype fp8 --reasoning-parser qwen3"
