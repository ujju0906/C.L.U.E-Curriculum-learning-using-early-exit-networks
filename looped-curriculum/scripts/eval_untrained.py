"""Reference point: untrained Ouro at each fixed k on the SAME test split as the trained arms."""
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lc.data.tasks import build_splits  # noqa: E402
from lc.eval.evaluate import evaluate  # noqa: E402
from lc.models import ouro_wrap as ow  # noqa: E402

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml"))
out = "results/untrained"
os.makedirs(out, exist_ok=True)
s = build_splits(cfg["task"], cfg["levels"], cfg["n_train"], cfg["n_val"], cfg["n_test"], **cfg.get("split_kwargs", {}))
tok, model = ow.load(cfg["model_id"])
model.eval()
exs = [e for lv in cfg["levels"] for e in s["test"][lv]]
ev = evaluate(model, tok, None, cfg["task"], s["shots"], exs, cfg, ow.newline_stop_ids(tok), cfg["lambda_max"], forced=True)
ev.pop("forced_records")
json.dump(ev, open(os.path.join(out, "eval.json"), "w"), indent=2)
for k, sm in ev["forced"].items():
    print(k, json.dumps(sm["overall"]))
