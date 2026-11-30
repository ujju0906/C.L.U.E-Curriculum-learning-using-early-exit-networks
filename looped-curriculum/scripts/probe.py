"""Zero-shot probe: untrained Ouro, accuracy at each forced k, per difficulty, for both tasks.

Uses the VALIDATION split (test stays untouched). Prints a table and writes results/probe/probe.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lc.data.tasks import build_splits  # noqa: E402
from lc.eval.evaluate import evaluate  # noqa: E402
from lc.models import ouro_wrap as ow  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "ByteDance/Ouro-1.4B"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
out_dir = "results/probe"
os.makedirs(out_dir, exist_ok=True)

tok, model = ow.load(MODEL)
stop_ids = ow.newline_stop_ids(tok)
model.eval()
cfg = {"max_new_tokens": 24, "k_max": 4, "gen_batch": 96}
summary = {}
for task, levels in (("countdown", [2, 3, 4]), ("arith", [1, 2, 3, 4])):
    s = build_splits(task, levels, 10, N, 10)
    exs = [e for lv in levels for e in s["val"][lv]]
    t0 = time.time()
    ev = evaluate(model, tok, None, task, s["shots"], exs, cfg, stop_ids, lam=0.0, forced=True)
    dt = time.time() - t0
    summary[task] = {"forced": ev["forced"], "sec": dt}
    print(f"\n== {task} (n={N}/level, {dt:.0f}s for {4 * len(exs)} greedy generations)")
    print("k  " + "  ".join(f"L{lv:<5}" for lv in levels) + "  all")
    for k, sm in ev["forced"].items():
        print(f"{k}  " + "  ".join(f"{sm[f'level_{lv}']['acc']:.3f} " for lv in levels) + f"  {sm['overall']['acc']:.3f}")
    ex_rec = ev["forced_records"][4][:6]
    print("sample k=4 answers:", [(r["level"], r["answer"], r["correct"]) for r in ex_rec])
json.dump(summary, open(os.path.join(out_dir, "probe.json"), "w"), indent=2)
