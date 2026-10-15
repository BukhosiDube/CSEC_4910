#!/bin/bash
# Create the Python environment with vLLM. Run ONCE, on a compute node, from the repo root:
#     salloc --partition=devel --cpus-per-task=4 --mem=32G --time=2:00:00
#     bash serving/setup_env.sh
# (YCRC asks for environments to be built on compute nodes, not the login node.)
set -euo pipefail
[ -f serving/cluster.env ] || { echo "Run from the repo root, after creating serving/cluster.env"; exit 1; }
source serving/cluster.env

module load miniconda
if [ -d "$CONDA_ENV" ]; then
    echo "Environment already exists at $CONDA_ENV (delete it first to rebuild)."
else
    conda create -y -p "$CONDA_ENV" python=3.12
fi

"$CONDA_ENV/bin/pip" install --upgrade pip
"$CONDA_ENV/bin/pip" install vllm pyyaml "huggingface_hub[cli]" pytest

# Record exactly what was installed (goes into the Methods section).
"$CONDA_ENV/bin/pip" freeze > serving/env_freeze.txt
"$CONDA_ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
echo "Done. Package list saved to serving/env_freeze.txt"
