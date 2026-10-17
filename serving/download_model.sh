#!/bin/bash
# Download a model's weights into scratch (HF_HOME). From the repo root:
#     bash serving/download_model.sh <models.yaml name>     e.g.  deepseek-v4-pro
#
# Big models take hours: run on the transfer node inside tmux so a dropped
# connection doesn't kill it (from the login node: `ssh transfer`):
#     ssh transfer  ->  tmux  ->  cd <repo>  ->  bash serving/download_model.sh deepseek-v4-pro
# Re-running is safe: files already downloaded are skipped. Scratch deletes
# files after 30 days, so re-run this before a job if the weights were purged.
#
# Bouchet storage occasionally reports "Disk quota exceeded" with plenty of room left
# (seen 2026-10-16; no real limit was being hit). The download is resumable, so a
# failed attempt is simply retried, up to MAX_ATTEMPTS times.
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

MAX_ATTEMPTS=${MAX_ATTEMPTS:-10}
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    echo "[$(date '+%F %T')] Downloading $REPO into $HF_HOME (attempt $attempt of $MAX_ATTEMPTS)"
    if "$CONDA_ENV/bin/hf" download "$REPO"; then
        echo "[$(date '+%F %T')] Download complete. Size on disk:"
        du -sh "$HF_HOME/hub/models--${REPO//\//--}"
        exit 0
    fi
    echo "[$(date '+%F %T')] Attempt $attempt failed; $(du -sh "$HF_HOME" | cut -f1) downloaded so far. Retrying in 60 s..."
    sleep 60
done
echo "Gave up after $MAX_ATTEMPTS attempts. Copy the first error lines above and tell Claude / YCRC."
exit 1
