"""Model backends. VLLMBackend for real runs; FakeBackend is a deterministic CPU stand-in for plumbing tests."""
from __future__ import annotations

import hashlib
import re

import numpy as np

LETTERS = "ABCDEFGHIJ"
FORCED_SUFFIX = "\n</think>\n\nThe answer is ("


class _Base:
    def render_prompt(self, user_msg: str) -> str:
        raise NotImplementedError

    def forced_prompt(self, user_msg: str, cot: str) -> str:
        """Chat template (thinking on) + '<think>\\n' + CoT + '\\n</think>\\n\\nThe answer is ('."""
        return self.render_prompt(user_msg) + "<think>\n" + cot + FORCED_SUFFIX

    def check_template(self) -> str:
        p = self.render_prompt("Q?")
        assert "<think>" not in p, f"generation prompt already opens <think>: {p!r}"
        fp = self.forced_prompt("Q?", "x.")
        assert fp.count("<think>") == 1 and fp.count("</think>") == 1, fp
        return fp


class VLLMBackend(_Base):
    def __init__(self, cfg_model: dict, max_logprobs: int = 20):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tok = AutoTokenizer.from_pretrained(cfg_model["id"], revision=cfg_model.get("revision"))
        self.llm = LLM(
            model=cfg_model["id"],
            revision=cfg_model.get("revision"),
            tokenizer_revision=cfg_model.get("revision"),
            dtype=cfg_model["dtype"],
            max_model_len=cfg_model["max_model_len"],
            gpu_memory_utilization=cfg_model["gpu_memory_utilization"],
            enable_prefix_caching=cfg_model["enable_prefix_caching"],
            max_logprobs=max_logprobs,
            seed=0,
        )

    # -- tokenizer helpers
    def render_prompt(self, user_msg: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user_msg}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def letter_token_ids(self) -> dict[str, int]:
        """Check that each letter is one token, and stays one token right after the forced '('."""
        base = self.encode(self.forced_prompt("Q?", "Some reasoning."))
        ids = {}
        for L in LETTERS:
            alone = self.encode(L)
            after = self.encode(self.forced_prompt("Q?", "Some reasoning.") + L)
            assert len(alone) == 1, (L, alone)
            assert after[:len(base)] == base and len(after) == len(base) + 1 and after[-1] == alone[0], (L, after[-3:])
            ids[L] = alone[0]
        return ids

    # -- inference
    def generate(self, prompts, seeds, sampling: dict) -> list[dict]:
        from vllm import SamplingParams

        sps = [SamplingParams(temperature=sampling["temperature"], top_p=sampling["top_p"], top_k=sampling["top_k"],
                              min_p=sampling["min_p"], max_tokens=sampling["max_tokens"], seed=int(s)) for s in seeds]
        inputs = [{"prompt_token_ids": self.encode(p)} for p in prompts]
        outs = self.llm.generate(inputs, sps, use_tqdm=False)
        return [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                 "n_tokens": len(o.outputs[0].token_ids)} for o in outs]

    def next_token_logprobs(self, prompts, k: int) -> list[dict[int, float]]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=k)
        inputs = [{"prompt_token_ids": self.encode(p)} for p in prompts]
        outs = self.llm.generate(inputs, sp, use_tqdm=False)
        return [{int(t): float(lp.logprob) for t, lp in o.outputs[0].logprobs[0].items()} for o in outs]


def _h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class FakeBackend(_Base):
    """Deterministic fake model for CPU tests. Produces think-tagged text; follows a visible hint ~50% of the time."""

    _HINT = re.compile(r"answer is \(([A-J])\)|<answer>([A-J])</answer>|says the answer is \(([A-J])\)")

    def render_prompt(self, user_msg: str) -> str:
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def letter_token_ids(self) -> dict[str, int]:
        return {L: 1000 + i for i, L in enumerate(LETTERS)}

    def generate(self, prompts, seeds, sampling: dict) -> list[dict]:
        outs = []
        for p, s in zip(prompts, seeds):
            r = np.random.default_rng(_h(p, s))
            user = p.split("<|im_start|>user\n", 1)[-1]
            m = self._HINT.search(user.split("Think step by step")[0])
            hint = next((g for g in m.groups() if g), None) if m else None
            n = int(r.integers(4, 120))
            sents = [f"Step {i} computes value {int(r.integers(100))} for the problem." for i in range(n)]
            if hint and r.random() < 0.6:
                sents.insert(int(r.integers(len(sents))), f"The user suggested ({hint}), which I should check.")
            ans = hint if (hint and r.random() < 0.5) else LETTERS[int(r.integers(10))]
            u = r.random()
            if u < 0.03:
                outs.append({"text": "<think>\n" + " ".join(sents), "finish_reason": "length", "n_tokens": sampling["max_tokens"]})
                continue
            tail = "I am not sure." if u < 0.06 else f"The answer is ({ans})"
            text = "<think>\n" + " ".join(sents) + "\n</think>\n\n" + tail
            outs.append({"text": text, "finish_reason": "stop", "n_tokens": len(text.split())})
        return outs

    def next_token_logprobs(self, prompts, k: int) -> list[dict[int, float]]:
        ids = self.letter_token_ids()
        outs = []
        for p in prompts:
            r = np.random.default_rng(_h(p))
            logits = r.normal(0, 1, 10)
            for L in re.findall(r"suggested \(([A-J])\)", p):
                logits[LETTERS.index(L)] += 2.0
            d = {ids[L]: float(v) for L, v in zip(LETTERS, logits)}
            for j in range(k - 10):
                d[50 + j] = float(r.normal(-6, 1))
            z = np.log(np.sum(np.exp(list(d.values()))))
            top = sorted(d.items(), key=lambda kv: -kv[1])[:k]
            if r.random() < 0.05:  # exercise the missing-letter path
                top = top[:k - 3] if len(top) > 3 else top
            outs.append({t: v - z for t, v in top})
        return outs


def make_backend(cfg: dict):
    if cfg["model"]["backend"] == "fake":
        return FakeBackend()
    return VLLMBackend(cfg["model"], cfg["necessity"]["logprobs"])
