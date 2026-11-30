# Sourced by every job. Paths per UNITY.md: big files live in /work, not home.
export LC_WORK=/work/pi_bashima_umass_edu/$USER
export HF_HOME=$LC_WORK/hf_cache
export PIP_CACHE_DIR=$LC_WORK/pip_cache
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$HOME/looped-curriculum/src
source $LC_WORK/venvs/lc/bin/activate
cd $HOME/looped-curriculum
