"""Thin wrapper around ByteDance/Ouro-1.4B to run exactly k recurrent loops.

Verified in modeling_ouro.py (HF main, 2026-11-26):
  * OuroModel.forward loops `for current_ut in range(self.total_ut_steps)` -> set the attribute to k.
  * KV cache slot = current_ut * num_layers + layer_idx, sized from config.total_ut_steps (=4),
    so any k <= 4 is safe at runtime.
  * OuroForCausalLM picks logits via early_exit_threshold (config 1.0) unless it is None; we set it
    to None so logits always come from the k-th loop's final hidden state.
  * OuroModel.forward returns (BaseModelOutputWithPast, hidden_states_list, gate_list).
"""
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_id: str, device="cuda", dtype=torch.bfloat16):
    # torch 2.5's mem-efficient SDPA kernel rejects Ouro's expanded padding mask
    # ("(*bias): last dimension must be contiguous"); use the flash/math kernels instead.
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, trust_remote_code=True, attn_implementation="sdpa"
    ).to(device)
    model.early_exit_threshold = None
    model.early_exit_step = None
    model.generation_config.pad_token_id = tok.pad_token_id
    return tok, model


def causal_lm(model):
    """Return the underlying OuroForCausalLM (unwraps peft)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def core(model):
    return causal_lm(model).model


def set_loops(model, k: int):
    assert 1 <= k <= core(model).config.total_ut_steps
    core(model).total_ut_steps = k


def newline_stop_ids(tok):
    """All vocab ids whose text contains a newline: answers are one line."""
    ids = []
    for tid in range(len(tok)):
        if "\n" in tok.decode([tid]):
            ids.append(tid)
    return ids + [tok.eos_token_id]


class LoopHead(nn.Module):
    """Picks k in 1..K from the loop-1 hidden state of the query tokens."""

    def __init__(self, hidden: int, k_max: int, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width), nn.GELU(),
                                 nn.Linear(width, k_max))
        nn.init.zeros_(self.net[-1].weight)   # start uniform over k: unbiased exploration
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats):
        return self.net(feats.float())


def _pos_ids(mask):
    return (mask.long().cumsum(-1) - 1).clamp(min=0)


def _mask4d(key_mask, q_len, dtype):
    """Additive (B,1,q,kv) mask: causal over the last q positions + key padding.

    We build it ourselves and pass it as {"full_attention": mask}: with transformers 4.56 the cached
    generate() path drops the padding mask for Ouro (padded rows attend to pads -> garbage).
    """
    B, kv = key_mask.shape
    dev = key_mask.device
    q_pos = torch.arange(kv - q_len, kv, device=dev)[:, None]
    k_pos = torch.arange(kv, device=dev)[None, :]
    allowed = (k_pos <= q_pos)[None, None] & key_mask.bool()[:, None, None, :]
    m = torch.zeros((B, 1, q_len, kv), dtype=dtype, device=dev)
    return m.masked_fill(~allowed, torch.finfo(dtype).min).contiguous()


def _forward(model, ids, key_mask, pos, cache=None, cache_position=None):
    dtype = causal_lm(model).lm_head.weight.dtype
    m = _mask4d(key_mask, ids.shape[1], dtype)
    out, hs, _ = core(model)(input_ids=ids, attention_mask={"full_attention": m}, position_ids=pos,
                             past_key_values=cache, use_cache=cache is not None,
                             cache_position=cache_position)
    return out, hs


def _new_cache(model):
    import sys
    mod = sys.modules[type(core(model)).__module__]
    cfg = core(model).config
    return mod.UniversalTransformerCache(cfg.num_hidden_layers * cfg.total_ut_steps)


@torch.no_grad()
def loop1_features(model, tok, prompts, query_lens, batch_size=64):
    """Mean of loop-1 hidden states over the query tokens (prompts are left-padded)."""
    set_loops(model, 1)
    dev = next(model.parameters()).device
    feats = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(dev)
        _, hs = _forward(model, enc.input_ids, enc.attention_mask, _pos_ids(enc.attention_mask))
        h = hs[0]
        T = h.shape[1]
        for j, q in enumerate(query_lens[i:i + batch_size]):
            feats.append(h[j, T - q:].float().mean(0))
    return torch.stack(feats)


@torch.no_grad()
def generate(model, tok, prompts, k, max_new_tokens, stop_ids, do_sample, batch_size=64):
    """Own KV-cached decode loop (temperature 1, no top-k/top-p when sampling; greedy otherwise).

    Returns list of (completion_token_ids incl. the stop token, completion_text).
    """
    set_loops(model, k)
    dev = next(model.parameters()).device
    stop_t = torch.tensor(sorted(set(stop_ids)), device=dev)
    lm_head = causal_lm(model).lm_head
    res = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(dev)
        ids, km = enc.input_ids, enc.attention_mask
        B, T = ids.shape
        pos = _pos_ids(km)
        cache = _new_cache(model)
        out, _ = _forward(model, ids, km, pos, cache, torch.arange(T, device=dev))
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        toks = []
        last_pos = pos[:, -1:]
        for t in range(max_new_tokens):
            logits = lm_head(out.last_hidden_state[:, -1]).float()
            nxt = torch.multinomial(torch.softmax(logits, -1), 1).squeeze(-1) if do_sample else logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), nxt)
            toks.append(nxt)
            done = done | torch.isin(nxt, stop_t)
            if bool(done.all()) or t == max_new_tokens - 1:
                break
            km = torch.cat([km, torch.ones((B, 1), dtype=km.dtype, device=dev)], 1)
            last_pos = last_pos + 1
            out, _ = _forward(model, nxt[:, None], km, last_pos, cache, torch.tensor([T + t], device=dev))
        gen = torch.stack(toks, 1).tolist()
        stop = set(stop_ids)
        for row in gen:
            ids_ = []
            for tt in row:
                ids_.append(tt)
                if tt in stop:
                    break
            res.append((ids_, tok.decode(ids_, skip_special_tokens=True)))
    return res


def completion_logprobs(model, prompt_ids, comp_ids, k, pad_id):
    """Sum and count of log p(completion | prompt) with exactly k loops. Grad flows (LoRA)."""
    set_loops(model, k)
    dev = next(model.parameters()).device
    seqs = [p + c for p, c in zip(prompt_ids, comp_ids)]
    T = max(map(len, seqs))
    C = max(map(len, comp_ids))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    cmask = torch.zeros((len(seqs), C), dtype=torch.float)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
        cmask[i, C - len(comp_ids[i]):] = 1
    ids, mask, cmask = ids.to(dev), mask.to(dev), cmask.to(dev)
    out, _ = _forward(model, ids, mask, _pos_ids(mask))
    h = out.last_hidden_state[:, T - C - 1:T - 1]
    logits = causal_lm(model).lm_head(h).float()
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, T - C:].unsqueeze(-1)).squeeze(-1)
    return (lp * cmask).sum(-1), cmask.sum(-1)
