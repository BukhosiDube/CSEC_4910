#!/bin/bash
# Create the Python environment with vLLM. Run ONCE per cluster, on a compute node, from the repo root:
#     Bouchet:  salloc --partition=devel --cpus-per-task=4 --mem=32G --time=2:00:00
#     Delta:    srun --account=bixt-delta-cpu --partition=cpu-interactive --cpus-per-task=4 --mem=32G --time=1:00:00 --pty bash
#     then:     bash serving/setup_env.sh
# (Both centres ask for environments to be built on compute nodes, not the login node.)
#
# Same package versions on every cluster: if serving/env_freeze.txt (Bouchet's exact
# package list, committed to git) exists and this is another cluster (CLUSTER_NAME in
# cluster.env), those exact versions are installed, and this cluster's own list is written
# to serving/env_freeze.<cluster>.txt so the two can be compared with `diff`.
set -euo pipefail
[ -f serving/cluster.env ] || { echo "Run from the repo root, after creating serving/cluster.env"; exit 1; }
source serving/cluster.env

CLUSTER_NAME=${CLUSTER_NAME:-bouchet}
if [ "$CLUSTER_NAME" = bouchet ]; then FREEZE=serving/env_freeze.txt; else FREEZE=serving/env_freeze.$CLUSTER_NAME.txt; fi
PINS=serving/env_freeze.txt
[ "$CLUSTER_NAME" != bouchet ] && [ -f "$PINS" ] || PINS=""
if [ "$CLUSTER_NAME" != bouchet ] && [ -z "$PINS" ]; then
    echo "serving/env_freeze.txt (Bouchet's package list) is missing: copy it from Bouchet and commit it"
    echo "first, so this cluster gets the same vLLM/torch versions. See docs/cluster_runbook.md section 12."
    exit 1
fi

set +u; module load "${CONDA_MODULE:-miniconda}"; set -u     # Lmod trips over `set -u`
command -v conda > /dev/null || { echo "conda not found after 'module load ${CONDA_MODULE:-miniconda}'"; exit 1; }
# Package download caches are throwaway: keep them out of home.
CACHE_DIR=${CACHE_DIR:-$SCRATCH_DIR/cache}
export CONDA_PKGS_DIRS="$CACHE_DIR/conda_pkgs"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"

if [ -x "$CONDA_ENV/bin/python" ]; then
    echo "Environment already exists at $CONDA_ENV; updating its packages."
elif [ -e "$CONDA_ENV" ]; then
    echo "Found a half-built environment at $CONDA_ENV (no working python inside)."
    echo "Remove it, then run this script again:   rm -rf $CONDA_ENV"
    exit 1
else
    conda create -y -p "$CONDA_ENV" python=3.12
fi

"$CONDA_ENV/bin/pip" install --upgrade pip
if [ -n "$PINS" ]; then
    echo "Installing Bouchet's exact package versions from $PINS"
    # Lines like "pkg @ file:///..." point at files on Bouchet: skip them (conda's own pip/setuptools).
    grep -vE '^#| @ file:' "$PINS" > "$CACHE_DIR/pins.txt"
    # A torch version like 2.13.0+cu130 exists only on PyTorch's own package index.
    CU=$(sed -n 's/^torch==[^+]*+\(cu[0-9]*\)$/\1/p' "$CACHE_DIR/pins.txt")
    "$CONDA_ENV/bin/pip" install -r "$CACHE_DIR/pins.txt" \
        ${CU:+--extra-index-url "https://download.pytorch.org/whl/$CU"}
else
    "$CONDA_ENV/bin/pip" install vllm pyyaml "huggingface_hub[cli]" ninja pytest
fi

# Record exactly what was installed (goes into the Methods section).
{ echo "# python $("$CONDA_ENV/bin/python" -c 'import platform; print(platform.python_version())')"
  "$CONDA_ENV/bin/pip" freeze; } > "$FREEZE"
"$CONDA_ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"
echo "Done. Package list saved to $FREEZE"
if [ -n "$PINS" ]; then
    echo "Differences from Bouchet's list (want none, apart from the '# python' and 'file://' lines):"
    diff "$PINS" "$FREEZE" || true
fi
