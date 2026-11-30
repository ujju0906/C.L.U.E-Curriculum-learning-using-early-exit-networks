#!/bin/bash -l
#SBATCH -J gate0-prefetch
#SBATCH -p cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:45:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out
# Download the pinned model and dataset revisions into $HF_HOME (no model loading).
set -euo pipefail
cd ~/cot-necessity
W=/work/pi_bashima_umass_edu/$USER
source "$W/venvs/cotnec/bin/activate"
export HF_HOME=$W/hf_cache
python - <<'PY'
import yaml
from huggingface_hub import snapshot_download
from src import data
c = yaml.safe_load(open("configs/gate0.yaml"))
print("model at", snapshot_download(c["model"]["id"], revision=c["model"]["revision"]))
df = data.load_mmlu_pro(c["data"])
pool = data.eligible_pool(df, c["data"]["categories"], c["data"]["n_options"])
print("mmlu-pro test rows", len(df), "eligible", len(pool))
PY
