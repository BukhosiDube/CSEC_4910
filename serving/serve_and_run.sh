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

# shellcheck disable=SC2086  # VLLM_CMD / VLLM_EXTRA_ARGS are intentionally word-split
$VLLM serve "$MODEL_REPO" --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" ${VLLM_EXTRA_ARGS:-} > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    rm -f "$ENDPOINT_FILE"
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    echo "[$(date -Is)] server stopped"
}
trap cleanup EXIT

deadline=$((SECONDS + ${HEALTH_TIMEOUT_MIN:-60} * 60))
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "vLLM exited before becoming healthy. Last lines of $SERVER_LOG:"; tail -n 40 "$SERVER_LOG"; exit 1
    fi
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
