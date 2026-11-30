#!/usr/bin/env bash
# Usage: scripts/run_local.sh <tasklist> <max_parallel>
# Task line: <arm> <seed> <config> <out_dir>. Runs with xargs -P, logs to $LOG_DIR/<arm>_s<seed>.log,
# skips runs whose eval.json exists, exits non-zero if any run failed. Safe to rerun (resumes).
set -u
TASKS="$1"
MAXP="$2"
cd "$(dirname "$0")/.."
export PY="${PY:-/venv/main/bin/python}"
export LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"

run_one() {
  local arm="$1" seed="$2" cfg="$3" out="$4"
  if [ -f "$out/eval.json" ]; then
    echo "[skip] $arm s$seed (eval.json exists)"
    return 0
  fi
  echo "[start] $arm s$seed $(date '+%F %T')"
  "$PY" -m cifar10_early_exit.train --config "$cfg" >> "$LOG_DIR/${arm}_s${seed}.log" 2>&1
  local rc=$?
  echo "[end] $arm s$seed rc=$rc $(date '+%F %T')"
  [ "$rc" -eq 0 ] || return 1   # keep xargs running the other tasks
}
export -f run_one

grep -v -E '^\s*(#|$)' "$TASKS" | xargs -P "$MAXP" -L 1 bash -c 'run_one "$@"' _
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "run_local: at least one run failed (xargs rc=$rc)"
  exit 1
fi
echo "run_local: all runs in $TASKS finished"
