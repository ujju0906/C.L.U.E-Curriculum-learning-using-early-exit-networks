#!/bin/bash -l
# Build the clue-robo venv on a CPU node and smoke-test robosuite env creation from the MH datasets.
#   sbatch slurm/build_venv.sbatch
#SBATCH -J clue-robo-venv
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o /work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo/logs/venv-%j.out
set -ex
module -q load python/3.10.14
W=/work/pi_bashima_umass_edu/ukonanurvina_umass_edu
VENV=$W/venvs/clue-robo
export PIP_CACHE_DIR=$W/pip_cache
uname -m; python3 --version
[ -d "$VENV" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# robomimic v0.5.0 is GitHub-only (PyPI stops at 0.3.0) and is paired with robosuite v1.5.1 (the v1.5 datasets'
# env_version). --no-deps skips egl_probe (cmake build, only needed for GPU offscreen rendering).
pip install "robosuite==1.5.1" "mujoco==3.3.0"   # mujoco 4.x breaks robosuite 1.5.1 (joint-type assert)
pip install --no-deps "robomimic @ https://github.com/ARISE-Initiative/robomimic/archive/refs/tags/v0.5.0.tar.gz"
pip install h5py psutil tqdm termcolor tensorboard tensorboardX imageio imageio-ffmpeg matplotlib \
    "huggingface_hub==0.23.4" "transformers==4.41.2" "diffusers==0.11.1" \
    numpy scipy pandas pyyaml fvcore
pip freeze > $W/clue-robo/logs/venv-freeze-$SLURM_JOB_ID.txt
python - <<'EOF'
import time, json, h5py, numpy as np, torch, robosuite, robomimic, mujoco
print("torch", torch.__version__, "robosuite", robosuite.__version__, "robomimic", robomimic.__version__, "mujoco", mujoco.__version__)
import robomimic.utils.obs_utils as ObsUtils, robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils   # pulls in algo/diffusers/transformers: check the pins import
ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]})
for t in ["lift", "can", "square"]:
    p = f"/work/pi_bashima_umass_edu/ukonanurvina_umass_edu/clue-robo/data/{t}/mh/low_dim_v15.hdf5"
    meta = FileUtils.get_env_metadata_from_dataset(p)
    env = EnvUtils.create_env_from_metadata(meta, render=False, render_offscreen=False, use_image_obs=False)
    o = env.reset(); t0 = time.time()
    for _ in range(200):
        o, r, d, info = env.step(np.zeros(7))
    print(t, {k: v.shape for k, v in o.items() if k in ("robot0_eef_pos", "object")}, "success", env.is_success(),
          "%.2f ms/step" % ((time.time() - t0) / 200 * 1e3))
EOF
