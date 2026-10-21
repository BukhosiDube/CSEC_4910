#!/bin/bash
# Quick check (~10 min, 1 H200 in the dev partition, short queue) that vLLM's DeepGEMM
# kernels work with our CUDA toolkit, before queueing for a whole node again.
# Runs a tiny FP8 model (Qwen/Qwen3-0.6B-FP8, ~1 GB, downloaded on first use) whose
# block-FP8 layers go through the same DeepGEMM code path that failed for DeepSeek.
# Submit from the repo root:   sbatch serving/jobs/check_deepgemm.sbatch
#SBATCH --job-name=ipd-check-deepgemm
#SBATCH --partition=gpu_devel
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=serving/logs/%x_%j.out
set -euo pipefail
[ -f serving/cluster.env ] || { echo "Submit from the repo root."; exit 1; }
source serving/cluster.env
source serving/job_env.sh
export HF_HOME
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

LOG=serving/logs/check_deepgemm_${SLURM_JOB_ID:-local}.vllm.log
if "$CONDA_ENV/bin/python" - 2>&1 <<'EOF' | tee "$LOG"
from vllm import LLM, SamplingParams
llm = LLM("Qwen/Qwen3-0.6B-FP8", max_model_len=2048, gpu_memory_utilization=0.5, enforce_eager=True)
out = llm.generate(["The Prisoner's Dilemma is"], SamplingParams(max_tokens=16, temperature=0))
print("GENERATED:", out[0].outputs[0].text)
EOF
then :; else echo "(python exited with an error; see above)"; fi

echo "=================== DeepGEMM messages ==================="
grep -iE "deep_?gemm" "$LOG" | grep -v "  #[0-9]" | cut -c1-220 | head -n 12 || echo "(none)"
echo "=================== RESULT ==================="
grep -qiE "Selected .*DeepGemm" "$LOG" && echo "DeepGEMM was used: yes" || echo "DeepGEMM was used: NO (test inconclusive)"
grep -q "home_path" "$LOG" && echo "CUDA toolkit error: STILL PRESENT" || echo "CUDA toolkit error: none"
grep -q "^GENERATED:" "$LOG" && echo "Generation: OK" || echo "Generation: FAILED"
