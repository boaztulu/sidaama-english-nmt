#!/bin/bash
# Creates the project environment on HiPerGator (CPU job; run once from the project root):
#   sbatch hpg/setup_env.slurm
# torch 2.11 with CUDA 12.8 runs on all three GPU partitions (L4, RTX PRO 6000, B200).
#SBATCH --job-name=sid_env
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpg/site.env"
source /etc/profile.d/modules.sh
module load conda/25.7.0
if [ ! -x "$ENV_DIR/bin/python" ]; then
  mamba create -y -p "$ENV_DIR" -c conda-forge python=3.11 pip
fi
PY="$ENV_DIR/bin/python"
"$PY" -m pip install --no-cache-dir --upgrade pip
"$PY" -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install --no-cache-dir "transformers==5.19.0" "accelerate==1.15.0" "peft==0.21.2" \
  sentencepiece sacrebleu datasets protobuf pandas
"$PY" - <<'PY'
import importlib.metadata as md
for p in ["torch", "transformers", "tokenizers", "accelerate", "peft", "sentencepiece",
          "sacrebleu", "datasets", "huggingface_hub", "protobuf", "numpy", "pandas"]:
    try:
        print(f"{p:16s} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"{p:16s} MISSING")
PY
echo "ENV DONE"
