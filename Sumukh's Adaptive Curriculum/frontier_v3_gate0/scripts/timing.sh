#!/usr/bin/env bash
# Timing (brief section 7 step 5): J_exit_f25, full train set, 2 epochs, max_parallel copies at once.
# Logs timings only. Writes to results/timing/ and logs/timing_*.log.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/venv/main/bin/python}"
mkdir -p logs results/timing
for mp in 1 2 3; do
  start=$(date +%s)
  pids=()
  for j in $(seq 0 $((mp - 1))); do
    "$PY" -m cifar10_early_exit.train --config "configs/generated/timing/mp${mp}_copy${j}.yaml" \
      > "logs/timing_mp${mp}_copy${j}.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  end=$(date +%s)
  # steady-state epoch time = epoch index 1 'seconds' of each copy
  ep1=$("$PY" - "$mp" <<'EOF'
import json, sys
mp = int(sys.argv[1])
secs = [json.load(open(f"results/timing/mp{mp}/copy{j}/metrics.json"))["history"][1]["seconds"] for j in range(mp)]
print(" ".join(f"{s:.1f}" for s in secs))
EOF
)
  echo "mp=$mp rc=$rc wall_s=$((end - start)) epoch1_seconds_per_copy=[$ep1]" | tee -a results/timing/timing.txt
done
