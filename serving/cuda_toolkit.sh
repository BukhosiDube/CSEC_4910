#!/bin/bash
# Sourced by GPU job scripts (after serving/cluster.env). Loads the CUDA toolkit that
# vLLM's DeepGEMM kernels need: DeepGEMM compiles small GPU kernels while the model
# loads and looks for the toolkit via CUDA_HOME. The pip-installed vLLM/torch bring
# the CUDA *runtime* but not the toolkit (compiler + headers).
# Without it, DeepSeek fails at load time with:
#   "Assertion error ... deep_jit/backend/cuda/backend.hpp:200: not home_path.empty() ..."
if [ -n "${CUDA_MODULE:-}" ]; then
    set +u                       # Lmod's module function trips over `set -u`
    module load "$CUDA_MODULE"
    set -u
    export CUDA_HOME=${CUDA_HOME:-${EBROOTCUDA:-}}
fi
if [ -z "${CUDA_HOME:-}" ] || [ ! -d "$CUDA_HOME" ]; then
    echo "WARNING: CUDA_HOME is not set to a CUDA toolkit; DeepGEMM (DeepSeek, GLM) will fail."
    echo "         Set CUDA_MODULE in serving/cluster.env (e.g. CUDA_MODULE=CUDA/12.9.1)."
else
    echo "CUDA toolkit: $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | tail -n 1))"
fi
