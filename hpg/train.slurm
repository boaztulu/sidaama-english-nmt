#!/bin/bash
# One training run of scripts/train_mt.py on one GPU. All arguments are passed to the script.
# Usage (from the project root): sbatch --job-name=NAME hpg/train.slurm --arch nllb ... --out runs/NAME
# The torch build is CUDA 12.8 (needed for the Blackwell GPUs).
# Models must already be in the cache: the job runs with HF_HUB_OFFLINE=1.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
# RTX PRO 6000 only: on the B200 nodes these runs kept the GPU nearly idle (one CPU core at 100 %,
# 0.8 to 8 s per step against 0.11 s here) and UFRC cancelled one under its idle-GPU policy (2026-11-25).
#SBATCH --partition=hpg-rtx6000
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpg/site.env"
export HF_HOME HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$PROJECT_DIR"
# GPU use every 5 minutes, so that low use is visible long before the idle-GPU policy acts.
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 300 > "logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.gpu" 2>/dev/null &
GPU_LOG_PID=$!
trap 'kill "$GPU_LOG_PID" 2>/dev/null || true' EXIT
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
"$ENV_DIR/bin/python" scripts/train_mt.py "$@"
echo "finished at $(date)"
