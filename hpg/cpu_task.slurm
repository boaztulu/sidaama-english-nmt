#!/bin/bash
# A short CPU task with the project environment, from the project root:
#   sbatch --job-name=NAME hpg/cpu_task.slurm scripts/some_script.py --args
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpg/site.env"
export HF_HOME HF_HUB_DISABLE_TELEMETRY=1
cd "$PROJECT_DIR"
"$ENV_DIR/bin/python" "$@"
