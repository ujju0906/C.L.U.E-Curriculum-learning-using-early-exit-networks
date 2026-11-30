import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from transformers import AutoModelForCausalLM
from lc.data.tasks import build_splits, make_prompt
from lc.models import ouro_wrap as ow
s = build_splits("countdown", [2, 3, 4], 10, 8, 4)
exs = [s["val"][2][0], s["val"][4][1], s["val"][3][2]]
prompts = [make_prompt("countdown", s["shots"], e) for e in exs]
for impl in ("sdpa", "eager"):
    tok, _ = ow.load("ByteDance/Ouro-1.4B")
    model = AutoModelForCausalLM.from_pretrained("ByteDance/Ouro-1.4B", dtype=torch.bfloat16, trust_remote_code=True, attn_implementation=impl).cuda().eval()
    model.early_exit_threshold = None
    with torch.no_grad():
        single = [model(**tok(p, return_tensors="pt").to("cuda"), use_cache=False).logits[0, -1].float() for p in prompts]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        print(impl, "pad counts", (enc.attention_mask == 0).sum(1).tolist())
        for name, kw in (("mask only", {}), ("mask+pos", {"position_ids": (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)})):
            b = model(**enc, use_cache=False, **kw).logits[:, -1].float()
            print(impl, name, "max|diff| per row:", [round((b[i] - single[i]).abs().max().item(), 3) for i in range(3)])
        g = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
        print(impl, "generate:", [tok.decode(r[enc.input_ids.shape[1]:]) for r in g])
        g1 = [tok.decode(model.generate(**tok(p, return_tensors="pt").to("cuda"), max_new_tokens=12, do_sample=False)[0][-12:]) for p in prompts]
        print(impl, "single generate:", g1)
    del model; torch.cuda.empty_cache()
