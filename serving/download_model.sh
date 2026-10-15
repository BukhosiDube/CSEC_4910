#!/bin/bash
# Download a model's weights into scratch (HF_HOME). From the repo root:
#     bash serving/download_model.sh <models.yaml name>     e.g.  deepseek-v4-pro
#
# Big models take hours: run on the transfer node inside tmux so a dropped
# connection doesn't kill it:
#     ssh transfer-bouchet.ycrc.yale.edu  ->  tmux  ->  cd <repo>  ->  bash serving/download_model.sh deepseek-v4-pro
# Re-running is safe: files already downloaded are skipped. Scratch deletes
# files after 30 days, so re-run this before a job if the weights were purged.
# Gated models (e.g. some licenses): run `$CONDA_ENV/bin/hf auth login` once first.
set -euo pipefail
[ -f serving/cluster.env ] || { echo "Run from the repo root, after creating serving/cluster.env"; exit 1; }
source serving/cluster.env
export HF_HOME
NAME=${1:?usage: download_model.sh <models.yaml name>}

# The repo id comes from config/models.yaml, so there is one place to change it.
REPO=$("$CONDA_ENV/bin/python" -c "
import sys, yaml
cfg = yaml.safe_load(open('config/models.yaml'))['models']
sys.exit(f'unknown model {sys.argv[1]!r}') if sys.argv[1] not in cfg else print(cfg[sys.argv[1]]['model'])
" "$NAME")

echo "Downloading $REPO into $HF_HOME"
"$CONDA_ENV/bin/hf" download "$REPO"
du -sh "$HF_HOME/hub/models--${REPO//\//--}"
