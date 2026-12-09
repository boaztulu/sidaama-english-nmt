#!/bin/bash
# Downloads pretrained models into the shared Hugging Face cache (CPU job, from the project root):
#   sbatch hpg/download_models.slurm facebook/nllb-200-distilled-600M google/mt5-large::spiece.model,*.json
# "repo::pattern,pattern" downloads only the matching files (for example a tokenizer).
#SBATCH --job-name=sid_dl
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpg/site.env"
export HF_HOME HF_HUB_DISABLE_TELEMETRY=1
"$ENV_DIR/bin/python" - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
DEFAULT = ["*.json", "*.bin", "*.safetensors", "*.model", "*.txt", "README.md"]
for item in sys.argv[1:]:
    repo, _, pats = item.partition("::")
    patterns = pats.split(",") if pats else DEFAULT
    path = snapshot_download(repo_id=repo, allow_patterns=patterns, max_workers=4)
    print(f"{repo} -> {path}", flush=True)
PY
du -sh "$HF_HOME"/hub/models--* 2>/dev/null | tail -n 30 || true
echo "DOWNLOAD DONE"
