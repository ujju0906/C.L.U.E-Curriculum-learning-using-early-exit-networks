#!/bin/bash
# Progress + ETA for every clue-* Slurm job on Unity (one ssh call per refresh). Run from the Mac:
#   bash scripts/track.sh            # once
#   bash scripts/track.sh 120        # refresh every 120 s (Ctrl-C to stop)
# Shows: robomimic baseline (epoch / 2000, rollout success per eval, ETA) and our runs (epoch / total,
# s/epoch, periodic success, final-eval progress, ETA), plus clue jobs that ended in the last 24 h.
INTERVAL="${1:-0}"

report() {
ssh -o BatchMode=yes -o ConnectTimeout=15 unity python3 - <<'PY'
import datetime as dt, json, re, subprocess, os

def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout

def hms(s):
    s = int(max(0, s)); return f"{s // 3600}h{s % 3600 // 60:02d}m"

now = dt.datetime.now()
print(f"== clue jobs on Unity  {now:%Y-%m-%d %H:%M:%S}  (pending in gpu-highvram: "
      f"{sh('squeue -p gpu-highvram -t PD -h | wc -l').strip()})")
rows = [l.split("|") for l in sh("squeue -u $USER -h -o '%i|%j|%T|%M|%S|%N|%R'").splitlines()]
rows = [r for r in rows if r[1].startswith("clue")]
if not rows:
    print("no clue jobs in the queue")
for jid, name, state, elapsed, start, node, reason in rows:
    head = f"\n[{jid}] {name}  {state}  elapsed {elapsed}  {node if state == 'RUNNING' else reason}"
    if state != "RUNNING":
        print(head); continue
    log = re.search(r"StdOut=(\S+)", sh(f"scontrol show job {jid}"))
    log = log.group(1) if log else None
    if not log or not os.path.exists(log):
        print(head, "(no log yet)"); continue
    txt = open(log, errors="ignore").read()
    try:
        t_el = (now - dt.datetime.fromisoformat(start)).total_seconds()
    except ValueError:
        t_el = None
    print(head)
    if "Traceback" in txt:
        print("  !! Traceback in log:", txt[txt.rfind("Traceback"):][-400:].replace("\n", " | "))
    if name.startswith("clue-bcrnn"):                               # robomimic BC-RNN baseline
        ep = [int(x) for x in re.findall(r"Train Epoch (\d+)", txt)]
        E = int((re.findall(r"epochs (\d+) rollout", txt) or ["2000"])[0])
        ev = re.findall(r"Epoch (\d+) Rollouts took ([\d.]+)s \(avg\) with results:.*?\"Success_Rate\": ([\d.]+)", txt, re.S)
        n = ep[-1] if ep else 0
        print(f"  baseline: epoch {n}/{E} ({100 * n / E:.0f}%)")
        if ev:
            sr = [float(s) * 100 for _, _, s in ev]
            print("  success by eval epoch: " + "  ".join(f"{e}:{s:.0f}%" for (e, _, _), s in zip(ev, sr)))
            print(f"  max {max(sr):.0f}%  last-3 mean {sum(sr[-3:]) / len(sr[-3:]):.0f}%")
        if n and t_el:
            print(f"  ETA ~{hms(t_el / n * (E - n))} (conservative: rollouts get shorter as success rises)")
    else:                                                           # our cluerobo runs
        meta = re.search(r'^\{"host".*$', txt, re.M)
        meta = json.loads(meta.group(0)) if meta else {}
        E = meta.get("epochs")
        task = re.search(r"^\s*\d+\s+(\w+)\s+(\w+)\s+s(\d+)", txt, re.M)
        if task:
            print(f"  run: {task.group(1)} / {task.group(2)} / seed {task.group(3)}   N_train {meta.get('N_train')}")
        eps = [json.loads(l) for l in re.findall(r'^\{"epoch".*$', txt, re.M)]
        per = [e["periodic_success"] for e in eps if "periodic_success" in e]
        evals = re.findall(r"\[eval\] (\S+): success ([\d.]+) blocks ([\d.]+) \((\d+)s\)", txt)
        if "[skip]" in txt:
            print("  skipped (eval.json exists)")
        elif evals or (E and eps and eps[-1]["epoch"] + 1 == E):   # training done -> final eval running
            done = len(evals); tot = 9
            print(f"  FINAL EVAL: {done}/{tot} conditions  " + "  ".join(f"{k}={float(s) * 100:.0f}%@{float(b):.2f}blk" for k, s, b, _ in evals))
            if done:
                avg = sum(int(t) for *_, t in evals) / done
                print(f"  ETA ~{hms(avg * (tot - done))}")
        elif eps and E:
            n = eps[-1]["epoch"] + 1
            spe = sorted(e["time_s"] for e in eps[-20:])[len(eps[-20:]) // 2]
            print(f"  training: epoch {n}/{E} ({100 * n / E:.0f}%)  {spe:.1f} s/epoch  train L1 per exit {eps[-1]['l1']}")
            if per:
                print("  periodic success (tau=0): " + "  ".join(f"{p * 100:.0f}%" for p in per))
            if t_el:
                print(f"  ETA ~{hms(t_el / n * (E - n) + 20 * 60)} (training + periodic evals, then ~20 min final eval)")
        else:
            print("  starting up / scoring (fixed_e2h) ...")
print("\n== ended in the last 24 h")
out = sh("sacct -u $USER -S $(date -d yesterday +%FT%T) -X -n --format=JobID%16,JobName%16,State%12,Elapsed"
         " | grep -E 'clue-(robo-venv|gsmoke|bcrnn|gate0|ee|eval) ' | grep -vE 'RUNNING|PENDING' | tail -15")
print(out.rstrip() or "(none)")
PY
}

if [ "$INTERVAL" -gt 0 ] 2>/dev/null; then
  while true; do clear; report; sleep "$INTERVAL"; done
else
  report
fi
