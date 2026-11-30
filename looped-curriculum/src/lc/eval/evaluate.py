"""Evaluation: accuracy and loops per difficulty, and answers at every forced k."""
from collections import defaultdict

import torch

from lc.data.tasks import extract, make_prompt, query_text, verify
from lc.models import ouro_wrap as ow


def _summ(records, lam):
    by = defaultdict(list)
    for r in records:
        by[r["level"]].append(r)
    def agg(rs):
        acc = sum(r["correct"] for r in rs) / len(rs)
        mk = sum(r["k"] for r in rs) / len(rs)
        return {"n": len(rs), "acc": acc, "mean_k": mk,
                "frac_k1": sum(r["k"] == 1 for r in rs) / len(rs),
                "score": acc - lam * mk}
    out = {"overall": agg(records)}
    out.update({f"level_{lv}": agg(rs) for lv, rs in sorted(by.items())})
    return out


def run_forced(model, tok, task, shots, examples, k, cfg, stop_ids):
    prompts = [make_prompt(task, shots, ex) for ex in examples]
    gens = ow.generate(model, tok, prompts, k, cfg["max_new_tokens"], stop_ids, do_sample=False,
                       batch_size=cfg.get("gen_batch", 64))
    return [{"level": ex["level"], "k": k, "answer": extract(task, t), "correct": verify(task, t, ex)}
            for ex, (_, t) in zip(examples, gens)]


def run_policy(model, tok, head, task, shots, examples, cfg, stop_ids):
    """k = argmax of the loop head, greedy decoding."""
    prompts = [make_prompt(task, shots, ex) for ex in examples]
    qlens = [len(tok(query_text(task, ex)).input_ids) for ex in examples]
    feats = ow.loop1_features(model, tok, prompts, qlens)
    with torch.no_grad():
        probs = torch.softmax(head(feats), -1).cpu()
    ks = (probs.argmax(-1) + 1).tolist()
    recs = [None] * len(examples)
    for k in sorted(set(ks)):
        idx = [i for i, kk in enumerate(ks) if kk == k]
        sub = run_forced(model, tok, task, shots, [examples[i] for i in idx], k, cfg, stop_ids)
        for i, r in zip(idx, sub):
            r["p_k"] = [round(p, 4) for p in probs[i].tolist()]
            recs[i] = r
    return recs


def evaluate(model, tok, head, task, shots, examples, cfg, stop_ids, lam, forced=True):
    out = {}
    if head is not None:
        recs = run_policy(model, tok, head, task, shots, examples, cfg, stop_ids)
        out["policy"] = _summ(recs, lam)
        out["policy_records"] = recs
    if forced:
        out["forced"] = {}
        for k in range(1, cfg["k_max"] + 1):
            recs = run_forced(model, tok, task, shots, examples, k, cfg, stop_ids)
            out["forced"][k] = _summ(recs, lam)
            out.setdefault("forced_records", {})[k] = recs
    return out
