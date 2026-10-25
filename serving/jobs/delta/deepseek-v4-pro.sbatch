#!/bin/bash
# DeepSeek V4 Pro on one Delta (NCSA) H200 node (8 GPUs). Same vLLM settings as on
# Bouchet: they live in serving/models/deepseek-v4-pro.sh, which both clusters' job files use.
# Submit from the repo root ON DELTA, giving the experiment config as the argument:
#     sbatch --time=06:00:00 serving/jobs/delta/deepseek-v4-pro.sbatch config/experiments/smoke.yaml
# Cost: billed to bixt-delta-gpu at 8 GPUs x charge factor 3.0 = ~24 of its 3,000 hours per
# hour of wall time (from start to finish, including weight loading). A shorter --time
# doesn't save hours by itself, but it usually starts sooner and caps the damage of a hang.
#SBATCH --job-name=ipd-deepseek-v4-pro
#SBATCH --account=bixt-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
# --mem=0 = the whole node (~2 TB), room to keep the prewarmed weights in RAM.
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --output=serving/logs/%x_%j.out

EXPERIMENT=${1:?usage: sbatch serving/jobs/delta/deepseek-v4-pro.sbatch <experiment.yaml>}
HEALTH_TIMEOUT_MIN=120         # weights come from /work/hdd (spinning disks), slower than Bouchet's scratch
PREWARM_WEIGHTS=1              # read the weights into RAM first (see serving/serve_and_run.sh)

source serving/models/deepseek-v4-pro.sh     # vLLM settings, shared with the Bouchet job file
source serving/serve_and_run.sh
