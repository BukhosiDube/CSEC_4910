#!/bin/bash
# How vLLM serves GLM-5.3 (native FP8, ~756 GB, fits one 8xH200 node). Sourced by this
# model's job file(s): change a setting here, not in a job file.
# From the vLLM recipe (recipes.vllm.ai/zai-org/GLM-5.3, checked 2026-10-23; needs vLLM
# >= 0.29 for the glm47 reasoning parser, transformers >= 5.15: our env has 0.31.0 / 5.17.0).
# Left out of the recipe's command on purpose:
#   --served-model-name glm-5.3      our code asks for the repo id (config/models.yaml `model:`)
#   --tool-call-parser / --enable-auto-tool-choice   we never use tool calls
MODEL_KEY=glm-5.3
HEALTH_TIMEOUT_MIN=${HEALTH_TIMEOUT_MIN:-90}
CONCURRENCY=32
TP_SIZE=8                       # one copy of the model split over the node's 8 GPUs
# vLLM's own wait for the engine to be ready (default 600 s) is shorter than this model's
# start-up: Bouchet job 30666941 (2026-10-26) loaded, sized its KV cache, then spent ~14 min
# compiling kernels, and the API server gave up at 10 min. Set above every HEALTH_TIMEOUT_MIN
# (90-120 min), so the job's own limit is the only one that applies.
export VLLM_ENGINE_READY_TIMEOUT_S=7200
# MTP = the model drafts 5 tokens ahead and checks them: faster, same output distribution.
# max-model-len: the recipe leaves the 1M-token default, which 8xH200 can't hold a useful KV
# cache for; we need prompt (<5k tokens) + max_tokens 32768, the same cap as the subjects.
VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --max-model-len 49152 \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 5 \
  --reasoning-parser glm47"
