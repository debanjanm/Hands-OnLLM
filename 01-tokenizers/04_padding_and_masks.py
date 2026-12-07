"""Padding, truncation and attention masks — batching sequences of different lengths.

Mirrors From-ScratchLLM 03-attention/02_causal_mask.py and 04-transformer-block
(batching). There every sequence in a batch had the same length. Real batches do
not, so the tokenizer pads the short ones and returns an `attention_mask`
(1 = real token, 0 = padding) that the model folds into its causal mask.

Two traps this file checks:
1. Right padding (pads after the text) is harmless for a causal model's real
   positions: a token never attends forward, so trailing pads can't affect it.
   It is the default for training.
2. Left padding (pads before the text) is what generation needs, so every row's
   last token is real and new tokens append cleanly. But then each row's first
   real token sits at position k > 0. Whether that matters depends on the
   position encoding:
   - RoPE (Llama, SmolLM, Qwen): attention scores depend only on the *distance*
     between tokens (From-ScratchLLM 03-attention/04_rope.py), so shifting every
     position by k changes nothing. The check below confirms it.
   - Absolute learned positions (GPT-2, From-ScratchLLM 02-embeddings): the
     shift changes the input, so you must pass `position_ids = cumsum(mask) - 1`.
   `generate()` always passes correct position ids, so it is safe either way.

Truncation cuts sequences to `max_length`; `truncation_side` picks which end.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import load, parse_args

if __name__ == "__main__":
    args = parse_args(__doc__)
    tok, model = load(args.real)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = ["the fox", "a language model predicts the next token", "padding"]

    # Reference: each sequence alone, no padding.
    with torch.no_grad():
        alone = [model(**tok(t, return_tensors="pt")).logits[0] for t in texts]
    lengths = [a.shape[0] for a in alone]

    # 1. Right padding.
    tok.padding_side = "right"
    batch = tok(texts, padding=True, return_tensors="pt")
    print("right-padded ids:\n", batch["input_ids"])
    print("attention_mask:\n", batch["attention_mask"])
    assert batch["attention_mask"].sum(1).tolist() == lengths
    with torch.no_grad():
        logits = model(**batch).logits
    for i, n in enumerate(lengths):
        assert torch.allclose(logits[i, :n], alone[i], atol=1e-4), f"row {i} differs"
    print("right padding: real positions match the unpadded run")

    # 2. Left padding, with and without corrected position ids.
    tok.padding_side = "left"
    batch = tok(texts, padding=True, return_tensors="pt")
    mask = batch["attention_mask"]
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    T = mask.shape[1]
    with torch.no_grad():
        fixed = model(**batch, position_ids=position_ids).logits
        shifted = model(**batch).logits
    for i, n in enumerate(lengths):
        assert torch.allclose(fixed[i, T - n:], alone[i], atol=1e-4), f"row {i} differs"
        assert torch.allclose(shifted[i, T - n:], alone[i], atol=1e-4), "RoPE is shift-invariant"
    print("left padding + RoPE: correct with or without position_ids (relative positions)")

    # Same experiment on a tiny GPT-2, which adds a learned absolute position vector.
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=64, n_layer=2, n_head=4,
                                      n_positions=256, bos_token_id=tok.bos_token_id,
                                      eos_token_id=tok.eos_token_id)).eval()
    with torch.no_grad():
        ref = gpt2(**tok(texts[0], return_tensors="pt")).logits[0]
        good = gpt2(**batch, position_ids=position_ids).logits[0, T - lengths[0]:]
        bad = gpt2(**batch).logits[0, T - lengths[0]:]
    assert torch.allclose(good, ref, atol=1e-4)
    drift = (bad - ref).abs().max().item()
    print(f"left padding + absolute positions: needs position_ids, else logits drift by {drift:.3g}")
    assert drift > 1e-3

    # 3. Truncation.
    cut = tok(texts[1], truncation=True, max_length=4)["input_ids"]
    assert len(cut) == 4
    tok.truncation_side = "left"
    cut_left = tok(texts[1], truncation=True, max_length=4)["input_ids"]
    full = tok(texts[1])["input_ids"]
    assert cut_left == full[-4:]
    print("truncation: right keeps", tok.decode(cut).strip()[:30], "| left keeps", tok.decode(cut_left))
    print("ok")
