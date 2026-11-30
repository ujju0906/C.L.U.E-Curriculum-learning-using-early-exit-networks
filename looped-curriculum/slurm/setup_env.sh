#!/bin/bash -l
#SBATCH -J lc-setup
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out
set -euo pipefail
module load python/3.11.7
W=/work/pi_bashima_umass_edu/$USER
mkdir -p $W/venvs $W/hf_cache $W/pip_cache
export PIP_CACHE_DIR=$W/pip_cache
python -m venv $W/venvs/lc
source $W/venvs/lc/bin/activate
pip install -U pip
pip install torch==2.5.1 transformers==4.56.2 peft==0.17.0 accelerate safetensors pyyaml numpy scipy sentencepiece
python -c "import torch, transformers, peft; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__)"
