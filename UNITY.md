# UNITY.md: Unity HPC cluster context (UMass)

Persistent context for Claude Code. Verified on 2026-11-04 by SSHing in. Items marked **(unverified)** were not checked.
Docs: https://unityhpc.org/ (official docs: https://docs.unity.rc.umass.edu)

## Who / access

- Login: `ukonanurvina_umass_edu`
- Slurm account: `pi_bashima_umass_edu` (the only one; PI = BASHLab). Fair-share 0.48 on 2026-11-04.
- QOS available: `short`, `normal`, `long`. Every partition has a 5-day limit.
- Shared lab account: heavy use by others lowers your queue priority.

## SSH

`~/.ssh/config` on the Mac already has:

```
Host unity
    Hostname login.unityhpc.org
    User ukonanurvina_umass_edu
    ForwardAgent yes
    IdentityFile ~/.ssh/id_ed25519

Host *.unity.rc.umass.edu          # compute nodes, reached through the login node
    User ukonanurvina_umass_edu
    IdentityFile ~/.ssh/id_ed25519
    ProxyJump unity
    ServerAliveInterval 60
    ServerAliveCountMax 3
    TCPKeepAlive yes
```

```sh
ssh unity                              # interactive login (lands on login1..N, e.g. login8)
ssh -o BatchMode=yes unity '<cmd>'     # one-off command (works from Claude Code, no prompt)
rsync -avP ./Specsy/ unity:~/smart-glance/Specsy/     # push code
rsync -avP unity:~/smart-glance/Specsy/results/ ./Specsy/results/   # pull results
```

Notes:
- Login nodes are for editing, `sbatch`, light jobs and file transfer only. **No training or model loading on login nodes.**
- A non-interactive `ssh unity '<cmd>'` has no `module` command. Use `ssh unity 'bash -lc "module avail"'` or start an interactive shell.
- Cloning from GitHub on Unity needs a PAT (no GitHub creds there). See the necrozema note in memory.

## Storage

| Path | What | Notes |
|---|---|---|
| `/home/ukonanurvina_umass_edu` | home | 100 GB quota, **42 GB used** on 2026-11-04. Existing: `690D/`, `Lab_acts/` (necrozema) |
| `/work/pi_bashima_umass_edu` | lab shared work space | Big datasets and checkpoints. Other members' dirs are read-only by courtesy |
| `/scratch`, `/scratch3`, `/scratch4` | scratch | Purged periodically **(unverified: check policy)** |
| `/project` | project space | **(unverified)** |
| `localscratch` (node feature) | node-local disk | Fast. Only on nodes with the `localscratch` feature. Copy data here for I/O-heavy training **(unverified path)** |

Put HF caches in `/work` or scratch, not home: `export HF_HOME=/work/pi_bashima_umass_edu/$USER/hf_cache`.

## Partitions and GPUs (counts are GPUs per node)

| GPU | VRAM | bf16 | Where | Notes |
|---|---|---|---|---|
| H200 NVL | 141 GB | yes | `gpu-highvram`, 1 node × 8 | newest, biggest |
| H100 | 80 GB | yes | `gpu-highvram`, 1 node × 4 (plus 1 more in another partition) | |
| GH200 (Grace Hopper) | 96 GB + unified | yes | `arm-gpu`, 4 nodes × 1 | **aarch64**, needs ARM wheels |
| A100 80 GB | 80 GB | yes | `gpu-highvram`, `ece-gpu`, `cbio-gpu`, ~17 nodes × 1–8 | the workhorse |
| A100 40 GB | 40 GB | yes | `gpu`, ~6 nodes × 2–4 | |
| L40S | 48 GB | yes | `gpu-highvram`, ~25 nodes × 4 | great price/perf |
| RTX PRO 6000 Blackwell | 48 GB (MIG slice) | yes | `gpu`, 1 node × 8 | sm_120 |
| A40 | 48 GB | yes | `gpu-highvram`, 3 × 4 | |
| RTX 8000 | 48 GB | no | `gpu-highvram`, 3 × 6 | Turing |
| L4 | 24 GB | yes | `gpu`, 4 nodes × 4–8 | |
| A16 / A4000 | 16 GB | yes | `gpu`, 3 nodes | |
| V100 | 16 or 32 GB | no | `gpu`, ~25 nodes × 2–4 | many are **ppc64le (POWER9)**: avoid for PyTorch |
| 2080 Ti / 1080 Ti / Titan X / M40 / 2080 | 8–12 GB | no | `gpu`, ~150 nodes | old, plentiful, no bf16 |

Other partitions: `cpu` (default, 139+ nodes, 24+ cores, 128+ GB), `cpu-preempt`, `gpu-preempt`, `arm`, `arm-preempt`, plus lab-specific ones (`astroth-*`, `cbio-*`, `ceewater_*`, `gaoseismolab-cpu`, `fsi-lab`, `ece-gpu`). Lab-specific partitions may reject jobs from our account; check with `sinfo` and test.

Useful node features for `--constraint`: `bf16`, `a100-80g`, `a100-40g`, `l40s`, `h100`, `h200`, `vram40`, `vram80`, `x86_64`, `ib` (InfiniBand), `localscratch`, `sm_80`/`sm_89`/`sm_90`.

## Picking a GPU for our projects

- **EmbeddingGemma 2 (744M, bf16 about 1.5 GB):** never fp16 (bf16 or fp32 only). One L40S or A100 is plenty. Use `--constraint=bf16` or an explicit GPU type.
- **Gemma 3 4B** fine-tune or LoRA: one A100 80 GB or L40S 48 GB.
- Stay on **x86_64** nodes unless you really need GH200. Avoid the ppc64le V100 nodes.

## Submitting jobs

```sh
# interactive GPU shell (1 L40S, 2 h)
srun -p gpu-highvram --gres=gpu:l40s:1 -c 8 --mem=48G -t 02:00:00 -A pi_bashima_umass_edu --pty bash

# batch
sbatch -p gpu-highvram --gres=gpu:l40s:1 -c 8 --mem=48G -t 04:00:00 -A pi_bashima_umass_edu job.sh
```

Minimal `job.sh`:

```bash
#!/bin/bash
#SBATCH -J specsy-train
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -A pi_bashima_umass_edu
#SBATCH -o logs/%x-%j.out

source ~/venvs/specsy/bin/activate        # create once on a compute node
export HF_HOME=/work/pi_bashima_umass_edu/$USER/hf_cache
python train.py
```

Monitoring and housekeeping:

```sh
squeue -u $USER                  # my jobs
scancel <jobid>                  # cancel
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ReqTRES
sinfo -p gpu-highvram -o "%N %G %t"        # node states
sshare -U                        # fair-share
nvidia-smi                       # on the compute node, inside the job
```

## Environment setup (check before relying on it)

- `module` is a shell function; it is missing in non-interactive `ssh` (use a login shell).
- `conda`, `mamba` and `uv` were **not found on PATH** on 2026-11-04. Use `module load` for Python/CUDA, then a venv. **(unverified: module names)**.
- Build venvs on a compute node of the same architecture you will run on (x86 vs aarch64 vs ppc64le).

## Gotchas

- Jobs that run on login nodes get killed. Use `srun`/`sbatch`.
- A job with no `--gres=gpu:...` gets no GPU.
- Pinning one GPU model (`gpu:l40s:1`) beats a bare `gpu:1`: you won't land on a V100 or 1080 Ti by accident.
- Time limit 5 days maximum; shorter jobs schedule faster. Prefer `-t` close to what you need.
- Don't write into other lab members' directories under `/work/pi_bashima_umass_edu`.

## Related project state

- necrozema (KD+SAM, DomainBed) lives at `~/Lab_acts/necrozema` on Unity. See memory `unity-necrozema-project`.
- Specsy / MetaGlance (EmbeddingGemma 2 workflow) currently runs only on the Mac. Training on Unity has not started.
