"""Perplexity must be scored with Gemma's start token. Runs on the CPU in seconds, no model needed: python tests/test_ppl_bos.py"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import eval_suite  # noqa: E402

BOS, VOCAB = 2, 50


class FakeGemma:
    """Per-row loss = its second token / 10, plus 3 if the row does not start with <bos>. Keeps every input it sees."""
    def __init__(self):
        self.seen = []

    def __call__(self, input_ids, attention_mask, token_type_ids, labels):
        assert torch.equal(input_ids, labels) and attention_mask.eq(1).all() and token_type_ids.eq(0).all()
        self.seen.append(input_ids.clone())
        return SimpleNamespace(loss=(input_ids[:, 1] / 10 + 3.0 * (input_ids[:, 0] != BOS)).mean())


# 6 blocks in batches of 4 and 2 with very different losses, so that an unweighted mean over batches gives a wrong answer
blocks = np.random.default_rng(0).integers(3, 10, size=(6, 16), dtype=np.int32)
blocks[4:] += 30
m = FakeGemma(); with_bos = eval_suite.ppl(m, blocks, 6, 4, "cpu", BOS); x = torch.cat(m.seen).numpy()
assert (x[:, 0] == BOS).all() and x.shape == blocks.shape and (x[:, 1:] == blocks[:, :-1]).all(), "wrong <bos> input"
assert math.isclose(with_bos, math.exp(np.mean(blocks[:, 0] / 10)), rel_tol=1e-5), "wrong average with <bos>"
m = FakeGemma(); without = eval_suite.ppl(m, blocks, 6, 4, "cpu"); x = torch.cat(m.seen).numpy()
assert (x == blocks).all(), "packed blocks must be unchanged without <bos>"
assert math.isclose(without, math.exp(np.mean(blocks[:, 1] / 10 + 3)), rel_tol=1e-5), "wrong average without <bos>"

# The calls in main(): right blocks, right token, and no silent fallback when the tokenizer has no <bos>
src = " ".join(Path(eval_suite.__file__).read_text().split())
for part in ("nv, nh, bos = min(nb, len(valid)), min(nb, len(held)), tok.bos_token_id",
             '"ppl_valid": round(ppl(model, valid, nv, 4, a.device, bos), 2)',
             '"ppl_heldout_channels": round(ppl(model, held, nh, 4, a.device, bos), 2)',
             '"ppl_valid_no_bos": round(ppl(model, valid, nv, 4, a.device), 2)',
             '"ppl_heldout_channels_no_bos": round(ppl(model, held, nh, 4, a.device), 2)',
             "assert tok.bos_token_id == 2"):
    assert src.count(part) == 1, f"expected exactly once in eval_suite.py: {part}"
print("ok: perplexity is scored with <bos>; the no-<bos> figures are reported separately")
