#!/bin/bash
# Separate environment for COMET scoring (unbabel-comet pins its own transformers and lightning
# versions, so it is kept apart from the training environment). CPU job, from the project root:
#   sbatch hpg/setup_eval_env.slurm
#SBATCH --job-name=sid_evalenv
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpg/site.env"
source /etc/profile.d/modules.sh
module load conda/25.7.0
EVAL_DIR="${ENV_DIR%/*}/sidaama_eval_bw"
if [ ! -x "$EVAL_DIR/bin/python" ]; then
  mamba create -y -p "$EVAL_DIR" -c conda-forge python=3.11 pip
fi
PY="$EVAL_DIR/bin/python"
"$PY" -m pip install --no-cache-dir --upgrade pip
"$PY" -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install --no-cache-dir unbabel-comet sacrebleu sentencepiece
"$PY" - <<'PY'
import importlib.metadata as md
for p in ["torch", "unbabel-comet", "transformers", "pytorch-lightning", "numpy", "sacrebleu"]:
    try:
        print(f"{p:18s} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"{p:18s} MISSING")
PY
echo "EVAL ENV DONE"
