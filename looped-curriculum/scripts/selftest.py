"""GPU self-test: k actually changes compute/outputs, padding is consistent, LoRA grads flow."""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from peft import LoraConfig, get_peft_model
from lc.data.tasks import build_splits, make_prompt, query_text, verify
from lc.models import ouro_wrap as ow
tok, model = ow.load("ByteDance/Ouro-1.4B"); model.eval()
stop = ow.newline_stop_ids(tok); print("stop ids", len(stop))
s = build_splits("countdown", [2, 3, 4], 10, 8, 4)
exs = [e for lv in (2, 3, 4) for e in s["val"][lv]]
prompts = [make_prompt("countdown", s["shots"], e) for e in exs]
for k in range(1, 5):
    t = time.time(); g = ow.generate(model, tok, prompts, k, 24, stop, do_sample=False)
    print(f"k={k} {time.time()-t:.1f}s acc={sum(verify('countdown', x[1], e) for x, e in zip(g, exs))}/{len(exs)}", [x[1] for x in g[:4]])
# padding consistency: our batched decode vs HF generate on single, unpadded prompts (known good)
for k in (1, 4):
    ow.set_loops(model, k)
    ref = []
    for p in prompts[:12]:
        e = tok(p, return_tensors="pt").to("cuda")
        o = model.generate(**e, max_new_tokens=24, do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        ref.append(tok.decode(o[0, e.input_ids.shape[1]:], skip_special_tokens=True))
    ours = [t for _, t in ow.generate(model, tok, prompts[:12], k, 24, stop, do_sample=False)]
    print(f"k={k} batched==single: {sum(a == b for a, b in zip(ref, ours))}/12", list(zip(ref, ours))[:3])
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
q = [len(tok(query_text("countdown", e)).input_ids) for e in exs]
f = ow.loop1_features(model, tok, prompts, q); print("feats", tuple(f.shape), f.norm(dim=-1)[:3].tolist())
gens = ow.generate(model, tok, prompts, 2, 24, stop, do_sample=True)
model.train()
pid = [tok(p).input_ids for p in prompts]
lp, n = ow.completion_logprobs(model, pid, [x[0] for x in gens], 2, tok.pad_token_id)
print("logprob/token", (lp / n)[:4].tolist())
(-lp.sum()).backward()
gn = sum(p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
print("lora grad norm", float(gn), "peak mem GB", torch.cuda.max_memory_allocated() / 1e9)
