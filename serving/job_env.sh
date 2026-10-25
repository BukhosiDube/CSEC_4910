#!/bin/bash
# Sourced by GPU job scripts right after serving/cluster.env. Sets up what vLLM needs
# at run time beyond the Python packages themselves:
#
# 1. PATH: put the env's bin/ first, like `conda activate` would. vLLM compiles some GPU
#    kernels on the fly (e.g. FlashInfer at the first generation step) and runs helper
#    programs such as `ninja` by name. Without this:
#      FileNotFoundError: [Errno 2] No such file or directory: 'ninja'
#
# 2. CUDA toolkit: DeepGEMM (DeepSeek, GLM) compiles kernels while the model loads and
#    finds the toolkit via CUDA_HOME. pip's vLLM/torch bring the CUDA runtime only.
#    Without it:  Assertion error ... backend.hpp:200: not home_path.empty() ...
export PATH="$CONDA_ENV/bin:$PATH"
if ! command -v ninja > /dev/null; then
    echo "WARNING: 'ninja' not found in $CONDA_ENV/bin; install it with: $CONDA_ENV/bin/pip install ninja"
fi

if [ -n "${CUDA_MODULE:-}" ]; then
    set +u                       # Lmod's module function trips over `set -u`
    # Modules a cluster loads by default that conflict with CUDA_MODULE (Delta: cudatoolkit).
    # shellcheck disable=SC2086
    if [ -n "${MODULES_UNLOAD:-}" ]; then module unload $MODULES_UNLOAD; fi
    module load "$CUDA_MODULE"
    set -u
    # Bouchet's modules set EBROOTCUDA; otherwise (e.g. Delta) find the toolkit from nvcc.
    NVCC=$(command -v nvcc || true)
    export CUDA_HOME=${CUDA_HOME:-${EBROOTCUDA:-${NVCC:+$(dirname "$(dirname "$NVCC")")}}}
fi
if [ -z "${CUDA_HOME:-}" ] || [ ! -d "$CUDA_HOME" ]; then
    echo "WARNING: CUDA_HOME is not set to a CUDA toolkit; DeepGEMM (DeepSeek, GLM) will fail."
    echo "         Set CUDA_MODULE in serving/cluster.env (e.g. CUDA_MODULE=CUDA/12.9.1)."
else
    echo "CUDA toolkit: $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | tail -n 1))"
fi
