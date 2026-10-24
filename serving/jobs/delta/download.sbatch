#!/bin/bash
# Download a model's weights on Delta, as a CPU job (Delta has no separate transfer node,
# and an hours-long download doesn't belong on a login node). Billed to the CPU allocation
# (bixt-delta-cpu), which has plenty of hours. Submit from the repo root ON DELTA:
#     sbatch serving/jobs/delta/download.sbatch deepseek-v4-pro
# Progress: serving/logs/ipd-download_<jobid>.out. Resubmitting resumes where it stopped.
#SBATCH --job-name=ipd-download
#SBATCH --account=bixt-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=serving/logs/%x_%j.out
exec bash serving/download_model.sh "${1:?usage: sbatch serving/jobs/delta/download.sbatch <models.yaml name>}"
