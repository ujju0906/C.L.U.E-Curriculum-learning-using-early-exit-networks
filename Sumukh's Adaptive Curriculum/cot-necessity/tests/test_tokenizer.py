"""Real Qwen3 tokenizer checks. Runs when QWEN3_TOKENIZER points at a tokenizer dir/ID; skipped otherwise."""
import os

import pytest

TOK = os.environ.get("QWEN3_TOKENIZER")
pytestmark = pytest.mark.skipif(not TOK, reason="set QWEN3_TOKENIZER to run")


@pytest.fixture(scope="module")
def backend():
    from transformers import AutoTokenizer

    from src.backends import VLLMBackend

    b = VLLMBackend.__new__(VLLMBackend)  # tokenizer only; no model
    b.tok = AutoTokenizer.from_pretrained(TOK)
    return b


def test_template_does_not_open_think(backend):
    p = backend.render_prompt("Q?")
    assert p.endswith("<|im_start|>assistant\n") and "<think>" not in p
    fp = backend.check_template()
    assert fp.endswith("<|im_start|>assistant\n<think>\nx.\n</think>\n\nThe answer is (")


def test_letters_single_tokens_after_paren(backend):
    ids = backend.letter_token_ids()
    assert len(set(ids.values())) == 10
