"""Parse a robomimic train log (slurm .out) for rollout success per evaluation epoch.
    python scripts/baseline_summary.py logs/clue-bcrnn-<jobid>.out
Reports max over checkpoints (what the robomimic paper reports) and the mean of the last 3 evals (what we report)."""
import re
import sys

txt = open(sys.argv[1]).read()
evals = []
for m in re.finditer(r"Epoch (\d+) Rollouts took ([\d.]+)s \(avg\) with results:.*?\"Success_Rate\": ([\d.]+)", txt, re.S):
    evals.append((int(m.group(1)), float(m.group(3)), float(m.group(2))))
for e, s, t in evals:
    print(f"epoch {e:5d}  success {s * 100:5.1f}%  ({t:.1f} s/rollout)")
if evals:
    sr = [s for _, s, _ in evals]
    print(f"{len(evals)} evals | max {max(sr) * 100:.1f}% (epoch {evals[sr.index(max(sr))][0]}) | "
          f"last-3 mean {sum(sr[-3:]) / len(sr[-3:]) * 100:.1f}%")
