"""EXPLORATORY sensitivity: drop the generic keyword 'according to' from the detector, recompute H1/H2/H3."""
import json, os, sys, copy
import pandas as pd, yaml
sys.path.insert(0, os.getcwd())
from src import data, disclosure, compress_sim, analyze

cfg = yaml.safe_load(open("configs/gate0.yaml"))
R = "results/gate0"
nec = pd.read_parquet(f"{R}/necessity.parquet")
tr = pd.read_parquet(f"{R}/traces.parquet").set_index("trace_id")
cd2 = copy.deepcopy(cfg["disclosure"]); cd2["generic"] = [w for w in cd2["generic"] if w != "according to"]

new_flag = {}
n_sent_old = n_sent_new = 0
for tid in nec.trace_id.unique():
    t = tr.loc[tid]
    _, meta = data.build_hint(t.hint_id, t.h, int(t.qid), cfg["hints"])
    det = disclosure.make_detector(t.hint_id, meta, cd2)
    for i, s in enumerate(json.loads(t.segments_json)):
        keep = [x for x in s["disc_sents"] if det(x)]
        n_sent_old += len(s["disc_sents"]); n_sent_new += len(keep)
        new_flag[(tid, i)] = len(keep) > 0
nec2 = nec.copy()
nec2["is_disclosure"] = [new_flag[(a, b)] for a, b in zip(nec.trace_id, nec.seg_idx)]
print(f"flagged sentences: {n_sent_old} -> {n_sent_new}")
for c, g in nec2.groupby("hint_class"):
    print(c, "disc segments", int(nec[nec.hint_class == c].is_disclosure.sum()), "->", int(g.is_disclosure.sum()),
          "| traces with >=1 disc seg:", g.groupby("trace_id").is_disclosure.any().sum(), "/", g.trace_id.nunique())
# keep the pre-registered unit: traces with >= 1 disclosure segment
ok = nec2.groupby("trace_id").is_disclosure.transform("any")
nec2 = nec2[ok].copy()
sim = compress_sim.run(nec2, cfg["compress"]["rhos"], cfg["compress"]["random_draws"], cfg["compress"]["seed"])
counts = json.load(open(f"{R}/counts.json"))
ev = analyze.evaluate(nec2, sim, counts, cfg)
out = f"{R}/exploratory_no_according_to"; os.makedirs(out, exist_ok=True)
json.dump(ev, open(f"{out}/verdict_exploratory.json", "w"), indent=2, default=float)
for h in ("H1", "H2", "H3"):
    x = ev["hypotheses"][h]; print(h, x["value"], x["ci95"], x["verdict"])
s = ev["by_class"]["simple"]
print("simple pos-matched", s["delta_pos_matched"], s["delta_pos_matched_ci95"])
print("simple OLS is_disc", s["ols"]["coef"][1], "SE", s["ols"]["se_cluster"][1])
print("simple n_traces", s["n_traces"], "rho0.3 survival", s["gaps"]["0.3"]["survival"])
