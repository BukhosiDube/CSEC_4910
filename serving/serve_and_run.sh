#!/bin/bash
# Shared body of every serving job. A job file in serving/jobs/ sets the variables
# below and then sources this script. Steps:
#   1. start vLLM in the background on this node
#   2. wait until /health answers (or vLLM dies / time runs out)
#   3. write serving/endpoints/<model>.json  <- the only link to the Python code
#   4. run the experiment (python -m experiments.run)
#   5. on exit, always: delete the endpoint file and stop vLLM
#
# Required:  MODEL_KEY (name in config/models.yaml), TP_SIZE, EXPERIMENT (config path)
# Optional:  VLLM_EXTRA_ARGS, HEALTH_TIMEOUT_MIN (default 60), CONCURRENCY (default 32),
#            RUN_EXTRA_ARGS (extra flags for experiments.run)
# For local testing only: CLUSTER_ENV, PY_CMD, VLLM_CMD override the defaults.
set -euo pipefail
: "${MODEL_KEY:?set MODEL_KEY}" "${TP_SIZE:?set TP_SIZE}" "${EXPERIMENT:?set EXPERIMENT}"
[ -f serving/serve_and_run.sh ] || { echo "Submit jobs from the repo root."; exit 1; }

CLUSTER_ENV=${CLUSTER_ENV:-serving/cluster.env}
source "$CLUSTER_ENV"
source serving/job_env.sh                  # PATH (ninja) + CUDA toolkit for on-the-fly kernel builds
export HF_HOME HF_HUB_OFFLINE=1            # weights must already be in scratch
PY=${PY_CMD:-$CONDA_ENV/bin/python}
VLLM=${VLLM_CMD:-$CONDA_ENV/bin/vllm}

read -r MODEL_REPO ENDPOINT_FILE < <("$PY" -c "
from llm.registry import load_model_configs
c = load_model_configs()['$MODEL_KEY']
print(c['model'], c['endpoint_file'])
" | tr -d '\r')
PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])' | tr -d '\r')
mkdir -p serving/logs "$(dirname "$ENDPOINT_FILE")"
SERVER_LOG=serving/logs/${MODEL_KEY}_${SLURM_JOB_ID:-local}.vllm.log

echo "[$(date -Is)] job ${SLURM_JOB_ID:-local} on $(hostname): $MODEL_KEY ($MODEL_REPO), TP=$TP_SIZE, port $PORT"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# PREWARM_WEIGHTS=1 (Delta): read every weight file once, front to back, before vLLM starts,
# so they sit in the node's RAM. vLLM's 8 processes otherwise read the files in scattered
# pieces, which spinning disks serve ~30x slower (Delta job 23168463 timed out at 50/66
# files after 2 h; a front-to-back read of all 893 GB took 8 min 40 s, job 23201101).
if [ "${PREWARM_WEIGHTS:-0}" = 1 ]; then
    SNAPSHOT=$(ls -d "$HF_HOME/hub/models--${MODEL_REPO//\//--}/snapshots/"*/ 2>/dev/null | tail -n 1 || true)
    if [ -z "$SNAPSHOT" ] || ! ls "$SNAPSHOT" | grep -q '\.safetensors$'; then
        echo "No weights found for $MODEL_REPO under $HF_HOME: run serving/download_model.sh $MODEL_KEY"; exit 1
    fi
    echo "[$(date -Is)] prewarm: reading $(ls "$SNAPSHOT" | grep -c '\.safetensors$') weight files into memory..."
    ( cd "$SNAPSHOT" && ls | grep '\.safetensors$' | xargs -P 8 -I{} dd if={} of=/dev/null bs=16M status=none )
    echo "[$(date -Is)] prewarm done"
fi

# Multi-node jobs (Qwen on 2 B200 nodes): this script runs on the job's first node, which
# serves the API as node-rank 0; each other node runs a headless vLLM started with srun.
# Flags per the vLLM multi-node docs (multiprocessing backend, no Ray).
NNODES=${SLURM_JOB_NUM_NODES:-1}
MULTINODE_ARGS=()
WORKER_PIDS=()
if (( NNODES > 1 )); then
    HEAD_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    HEAD_ADDR=$(getent ahostsv4 "$HEAD_HOST" | awk 'NR == 1 {print $1}')
    MULTINODE_ARGS=(--nnodes "$NNODES" --master-addr "$HEAD_ADDR")
    echo "multi-node: $NNODES nodes ($(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd ' ')), head $HEAD_ADDR"
    for (( rank = 1; rank < NNODES; rank++ )); do
        # shellcheck disable=SC2086
        srun --nodes=1 --ntasks=1 --relative="$rank" --export=ALL \
            $VLLM serve "$MODEL_REPO" --tensor-parallel-size "$TP_SIZE" \
            "${MULTINODE_ARGS[@]}" --node-rank "$rank" --headless ${VLLM_EXTRA_ARGS:-} \
            > "serving/logs/${MODEL_KEY}_${SLURM_JOB_ID:-local}.rank${rank}.vllm.log" 2>&1 &
        WORKER_PIDS+=($!)
    done
    MULTINODE_ARGS+=(--node-rank 0)
fi

# shellcheck disable=SC2086  # VLLM_CMD / VLLM_EXTRA_ARGS are intentionally word-split
$VLLM serve "$MODEL_REPO" --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" ${MULTINODE_ARGS[@]+"${MULTINODE_ARGS[@]}"} \
    ${VLLM_EXTRA_ARGS:-} > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    rm -f "$ENDPOINT_FILE"
    local pids=("$SERVER_PID" ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}) pid waited=0
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    # Give vLLM up to 60 s to exit, then force it. Never wait without a limit: on Delta job
    # 23201395 a plain `wait` hung for ~1 h 45 min after the health timeout, burning GPU hours.
    while (( waited < 60 )); do
        alive=0
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
        (( alive )) || break
        sleep 5; waited=$((waited + 5))
    done
    for pid in "${pids[@]}"; do kill -9 "$pid" 2>/dev/null || true; done
    # Anything vLLM started that is still alive is killed by Slurm when this script exits.
    echo "[$(date -Is)] server stopped"
}
trap cleanup EXIT

deadline=$((SECONDS + ${HEALTH_TIMEOUT_MIN:-60} * 60))
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "vLLM exited before becoming healthy. Last lines of $SERVER_LOG:"; tail -n 40 "$SERVER_LOG"; exit 1
    fi
    for pid in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "A vLLM worker node exited early. See serving/logs/${MODEL_KEY}_${SLURM_JOB_ID:-local}.rank*.vllm.log"
            exit 1
        fi
    done
    if (( SECONDS > deadline )); then
        echo "vLLM not healthy after ${HEALTH_TIMEOUT_MIN:-60} min. See $SERVER_LOG"; exit 1
    fi
    sleep 10
done
echo "[$(date -Is)] vLLM healthy after ${SECONDS}s"

echo "{\"base_url\": \"http://127.0.0.1:$PORT/v1\"}" > "$ENDPOINT_FILE"
# shellcheck disable=SC2086
# Only this model's games: a plan like main.yaml lists several subjects, each served by its own job.
"$PY" -m experiments.run "$EXPERIMENT" --subject "$MODEL_KEY" --concurrency "${CONCURRENCY:-32}" ${RUN_EXTRA_ARGS:-}
