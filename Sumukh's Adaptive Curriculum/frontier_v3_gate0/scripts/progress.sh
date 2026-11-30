#!/usr/bin/env bash
# Run on the Mac: shows Gate 0 progress on the Vast instance (finished count, running runs + epoch, failures, GPU).
ssh -o BatchMode=yes vast4090 'cd /workspace/multiexit_frontier_v3
echo "finished: $(ls results/frontier_v3/*/s*/eval.json 2>/dev/null | wc -l)/45"
for d in results/frontier_v3/*/s*; do
  [ -f "$d/eval.json" ] || [ ! -f "$d/config.json" ] || \
    echo "running: $d  epoch $(ls "$d/p_dumps" 2>/dev/null | wc -l)/$(grep -o "\"epochs\": [0-9]*" "$d/config.json" | grep -o "[0-9]*$")"
done
echo "failed: $(grep -c "rc=[1-9]" logs/gate0_driver.log)"
grep -E "PHASE1_DONE|PHASE2_DONE|GATE0_FAILED" logs/gate0_driver.log
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed "s/^/GPU: /"' 2>&1 | grep -v -E "^(Welcome|Have fun|AI agents)"
