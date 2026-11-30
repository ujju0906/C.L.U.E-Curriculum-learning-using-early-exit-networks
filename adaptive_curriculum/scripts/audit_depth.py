"""Audit the v2 depth signal: is the stored (training-time, EMA, only-updated-when-sampled) depth stale?

For every finished run, reload final.pt, recompute a *fresh* strict depth for every training image (eval mode, no
augmentation, no EMA) and compare it with the stored depth.pt. Also re-derives the sampler weights the run would use
next (moved term set to 0, since prev_depth is not saved) to count effectively starved samples.

    python scripts/audit_depth.py results/c100/e40      # writes <root>/audit_depth.csv
"""
import glob
import json
import pathlib
import sys

import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from cifar10_early_exit import data as D  # noqa: E402
from cifar10_early_exit.model import MultiExitResNet18, exit_depth  # noqa: E402


@torch.no_grad()
def fresh_depth(cfg):
    d = cfg["data"]
    name = d.get("dataset", "cifar10")
    n_total = len(D.IndexedCIFAR10(d["root"], True, None, name=name))
    tr_idx, _ = D.split_indices(n_total, d.get("val_size", 0), d.get("split_seed", 0))
    ds = D.IndexedCIFAR10(d["root"], True, D.transforms_for(False, name), None, name, tr_idx)
    loader = torch.utils.data.DataLoader(ds, batch_size=250, shuffle=False, num_workers=0)
    return ds, loader


def main(root):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rows, cache = [], {}
    for run in sorted(glob.glob(f"{root}/*/s[0-9]")):
        if not pathlib.Path(run, "final.pt").exists():
            continue
        cfg = json.load(open(f"{run}/config.json"))
        cfg["data"]["root"] = str(pathlib.Path(__file__).resolve().parent.parent / "data")
        key = json.dumps(cfg["data"], sort_keys=True)
        if key not in cache:
            cache[key] = fresh_depth(cfg)
        ds, loader = cache[key]
        nc = D.STATS[cfg["data"]["dataset"]][2]
        model = MultiExitResNet18(num_classes=nc, exit_emb=cfg["model"]["exit_emb"])
        model.load_state_dict(torch.load(f"{run}/final.pt", map_location="cpu")["model"])
        model.to(dev).eval()
        fresh, correct = [], torch.zeros(4)
        for _, x, y in loader:
            logits = [l.float().cpu() for l in model(x.to(dev))]
            fresh.append(exit_depth(logits, "strict", labels=y))
            correct += torch.tensor([(l.argmax(-1) == y).sum().item() for l in logits], dtype=torch.float)
        fresh = torch.cat(fresh)
        stored = torch.load(f"{run}/depth.pt", map_location="cpu")["depth"].float()
        s = cfg["sampler"]
        w = D.adaptive_weights(stored.double(), stored.double(), 4, s.get("uniform_frac", 1.0), s["beta"], s["eps"],
                               s.get("frontier", "absolute")) if s["kind"] == "adaptive" else torch.full_like(stored, 1 / len(stored)).double()
        draws = w * len(w)                                    # expected draws next epoch
        hard_st = stored >= 3.5
        starved = draws < 0.1
        rows.append({
            "arm": cfg["arm"], "seed": cfg["seed"],
            "clean_train_acc_exit1": (correct[0] / len(ds)).item(), "clean_train_acc_exit4": (correct[3] / len(ds)).item(),
            "stored_hard": hard_st.float().mean().item(), "fresh_hard": (fresh >= 3.5).float().mean().item(),
            "stored_easy": (stored < 1.5).float().mean().item(), "fresh_easy": (fresh < 1.5).float().mean().item(),
            "stored_mean": stored.mean().item(), "fresh_mean": fresh.mean().item(),
            "spearman": stats.spearmanr(stored.numpy(), fresh.numpy()).correlation,
            "stored_hard_but_fresh_d1": ((fresh[hard_st] == 1).float().mean().item() if hard_st.any() else float("nan")),
            "stored_hard_but_fresh_le2": ((fresh[hard_st] <= 2).float().mean().item() if hard_st.any() else float("nan")),
            "frac_starved_lt0.1_draws": starved.float().mean().item(),
            "starved_mean_stored_depth": stored[starved].mean().item() if starved.any() else float("nan"),
            "starved_fresh_d1": (fresh[starved] == 1).float().mean().item() if starved.any() else float("nan"),
            "stored_exactly_4": (stored == 4.0).float().mean().item(),
        })
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{root}/audit_depth.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby("arm").mean(numeric_only=True).drop(columns="seed").round(4).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
