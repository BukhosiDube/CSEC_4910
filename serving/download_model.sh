#!/bin/bash
# Download a model's weights into scratch (HF_HOME). From the repo root:
#     bash serving/download_model.sh <models.yaml name>     e.g.  deepseek-v4-pro
#
# Big models take hours: run on the transfer node inside tmux so a dropped
# connection doesn't kill it (from the login node: `ssh transfer`):
#     ssh transfer  ->  tmux  ->  cd <repo>  ->  bash serving/download_model.sh deepseek-v4-pro
# On Delta (no transfer node), run it as a CPU job instead:
#     sbatch serving/jobs/delta/download.sbatch deepseek-v4-pro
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
        echo "[$(date '+%F %T')] Download finished. Verifying against the model's weight index..."
        # (du is misleading here: the snapshot folder holds links into the cache.)
        "$CONDA_ENV/bin/python" - "$HF_HOME/hub/models--${REPO//\//--}" <<'EOF'
import glob, json, os, sys
snap = sorted(glob.glob(os.path.join(sys.argv[1], "snapshots", "*")))[-1]
index = glob.glob(os.path.join(snap, "*.index.json"))
if not index:
    sys.exit(f"no *.index.json in {snap}: cannot verify")
idx = json.load(open(index[0]))
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not os.path.exists(os.path.join(snap, s))]
on_disk = sum(os.path.getsize(os.path.join(snap, s)) for s in shards if s not in missing)
print(f"revision {os.path.basename(snap)}")
print(f"{len(shards)} weight files, {len(missing)} missing; "
      f"index total {idx['metadata']['total_size']/1e9:.1f} GB, on disk {on_disk/1e9:.1f} GB")
sys.exit(1 if missing else 0)
EOF
        exit $?
    fi
    echo "[$(date '+%F %T')] Attempt $attempt failed; $(du -sh "$HF_HOME" | cut -f1) downloaded so far. Retrying in 60 s..."
    sleep 60
done
echo "Gave up after $MAX_ATTEMPTS attempts. Copy the first error lines above and tell Claude / YCRC."
exit 1
