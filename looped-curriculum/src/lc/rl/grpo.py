"""Minimal GRPO with a learned loop count.

Per step: P prompts x G rollouts. Each rollout samples k ~ LoopHead, generates with exactly k loops,
gets r = correct - lambda_t * k. Advantage = group-normalised r. One gradient step per batch
(on-policy, so the PPO ratio is 1 and clipping is inactive; no reference-model KL, beta = 0).
Loss = -A * mean_t log p(token_t)  (LoRA)  +  -A * log p(k)  (loop head).
"""
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model

from lc.data.curriculum import SAMPLERS, lambda_at
from lc.data.tasks import build_splits, make_prompt, query_text, verify
from lc.eval.evaluate import evaluate
from lc.models import ouro_wrap as ow


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _meta(cfg):
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    import peft
    import transformers
    return {"config": cfg, "python": sys.version, "torch": torch.__version__,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "code_hash": sh("cat $(find src -name '*.py' | sort) | sha1sum | cut -c1-12"),
            "slurm_job": os.environ.get("SLURM_JOB_ID")}


def train(cfg: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "eval.json")):
        print("eval.json exists, skipping", out_dir)
        return
    set_seed(cfg["seed"])
    json.dump(_meta(cfg), open(os.path.join(out_dir, "meta.json"), "w"), indent=2)

    task, levels = cfg["task"], cfg["levels"]
    splits = build_splits(task, levels, cfg["n_train"], cfg["n_val"], cfg["n_test"], **cfg.get("split_kwargs", {}))
    shots = splits["shots"]
    tok, model = ow.load(cfg["model_id"])
    stop_ids = ow.newline_stop_ids(tok)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = True
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    head = ow.LoopHead(ow.core(model).config.hidden_size, cfg["k_max"]).cuda()
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"]},
        {"params": head.parameters(), "lr": cfg["head_lr"]},
    ], weight_decay=0.0)

    S, P, G, K = cfg["steps"], cfg["prompts_per_step"], cfg["group_size"], cfg["k_max"]
    rng = random.Random(cfg["seed"])
    sampler = SAMPLERS[cfg["curriculum"]](splits["train"], S, rng, **cfg.get("curriculum_kwargs", {}))
    mlog = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    val_examples = [e for lv in levels for e in splits["val"][lv]]

    for step in range(S):
        t0 = time.time()
        lam = lambda_at(step, S, cfg["lambda_max"], cfg["lambda_schedule"], **cfg.get("lambda_kwargs", {}))
        exs = sampler.sample(step, P)
        prompts = [make_prompt(task, shots, e) for e in exs]
        qlens = [len(tok(query_text(task, e)).input_ids) for e in exs]
        prompt_ids = [tok(p).input_ids for p in prompts]

        model.eval()
        feats = ow.loop1_features(model, tok, prompts, qlens)
        logits_k = head(feats)                                   # (P, K) with grad
        dist = torch.distributions.Categorical(logits=logits_k)
        kidx = dist.sample((G,)).T                               # (P, G) in 0..K-1
        ks = (kidx + 1).tolist()

        flat = [(i, g, ks[i][g]) for i in range(P) for g in range(G)]
        comp = {}
        for k in range(1, K + 1):
            items = [(i, g) for i, g, kk in flat if kk == k]
            if not items:
                continue
            gens = ow.generate(model, tok, [prompts[i] for i, _ in items], k, cfg["max_new_tokens"],
                               stop_ids, do_sample=True, batch_size=cfg.get("gen_batch", 64))
            for (i, g), (ids, text) in zip(items, gens):
                comp[(i, g)] = (ids, text, verify(task, text, exs[i]))

        correct = torch.tensor([[float(comp[(i, g)][2]) for g in range(G)] for i in range(P)])
        kt = torch.tensor(ks, dtype=torch.float)
        reward = correct - lam * kt
        std = reward.std(-1, keepdim=True)
        adv = (reward - reward.mean(-1, keepdim=True)) / (std + 1e-6)
        dead = (std.squeeze(-1) < 1e-8)

        # ---- update ----
        model.train()
        opt.zero_grad(set_to_none=True)
        n_roll = P * G
        head_loss = -(adv.cuda() * dist.log_prob(kidx.T).T).sum() / n_roll   # log_prob wants (G, P)
        head_loss.backward()
        live = [(i, g, k) for i, g, k in flat if not dead[i]]
        tok_loss_total = 0.0
        mb = cfg.get("train_microbatch", 16)
        for k in range(1, K + 1):
            items = [(i, g) for i, g, kk in live if kk == k]
            for j in range(0, len(items), mb):
                chunk = items[j:j + mb]
                lp_sum, n_tok = ow.completion_logprobs(model, [prompt_ids[i] for i, _ in chunk],
                                                       [comp[(i, g)][0] for i, g in chunk], k, tok.pad_token_id)
                a = torch.tensor([adv[i, g].item() for i, g in chunk], device=lp_sum.device)
                loss = -(a * lp_sum / n_tok.clamp(min=1)).sum() / n_roll
                loss.backward()
                tok_loss_total += loss.item()
        gn = torch.nn.utils.clip_grad_norm_([p for g_ in opt.param_groups for p in g_["params"]], cfg["grad_clip"])
        opt.step()

        # ---- curriculum + logging ----
        res = [(exs[i]["level"], bool(correct[i, g])) for i in range(P) for g in range(G)]
        sampler.update(step, res)
        lvl_acc = {}
        for lv in levels:
            c = [c for l, c in res if l == lv]
            if c:
                lvl_acc[str(lv)] = sum(c) / len(c)
        hist = Counter(sum(ks, []))
        probs = torch.softmax(logits_k.detach(), -1)
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum(-1).mean())
        rec = {"step": step, "lambda": lam, "reward": reward.mean().item(), "acc": correct.mean().item(),
               "mean_k": kt.mean().item(), "k_hist": {str(k): hist.get(k, 0) for k in range(1, K + 1)},
               "frac_k1": hist.get(1, 0) / n_roll, "dead_frac": dead.float().mean().item(),
               "head_entropy": ent, "head_entropy_max": math.log(K), "acc_by_level": lvl_acc,
               "batch_levels": dict(Counter(str(e["level"]) for e in exs)), **sampler.state(),
               "head_loss": head_loss.item(), "tok_loss": tok_loss_total, "grad_norm": float(gn),
               "sec": time.time() - t0}
        mlog.write(json.dumps(rec) + "\n")
        mlog.flush()
        if step % 5 == 0:
            print(json.dumps({k: rec[k] for k in ("step", "lambda", "reward", "acc", "mean_k", "frac_k1",
                                                  "dead_frac", "head_entropy", "frontier", "sec")}), flush=True)

        if cfg.get("val_every") and (step + 1) % cfg["val_every"] == 0 and step + 1 < S:
            model.eval()
            v = evaluate(model, tok, head, task, shots, val_examples, cfg, stop_ids, cfg["lambda_max"], forced=False)
            mlog.write(json.dumps({"step": step + 1, "val": v["policy"]}) + "\n")
            mlog.flush()
            print("VAL", step + 1, json.dumps(v["policy"]["overall"]), flush=True)

    if hasattr(sampler, "unlocks"):
        json.dump(sampler.unlocks, open(os.path.join(out_dir, "unlocks.json"), "w"))
    ck = os.path.join(out_dir, "checkpoint")
    model.save_pretrained(ck)
    torch.save(head.state_dict(), os.path.join(ck, "loop_head.pt"))

    # ---- final evaluation on the untouched test split ----
    model.eval()
    test_examples = [e for lv in levels for e in splits["test"][lv]]
    ev = evaluate(model, tok, head, task, shots, test_examples, cfg, stop_ids, cfg["lambda_max"], forced=True)
    with open(os.path.join(out_dir, "records.jsonl"), "w") as f:
        for r in ev.pop("policy_records"):
            f.write(json.dumps({"mode": "policy", **r}) + "\n")
        for k, rs in ev.pop("forced_records").items():
            for r in rs:
                f.write(json.dumps({"mode": f"forced_k{k}", **r}) + "\n")
    json.dump(ev, open(os.path.join(out_dir, "eval.json"), "w"), indent=2)
    print("TEST policy", json.dumps(ev["policy"], indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=yamlvalue")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["seed"] = a.seed
    train(cfg, a.out)
