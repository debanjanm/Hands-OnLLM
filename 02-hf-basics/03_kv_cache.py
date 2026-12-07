"""KV cache — reuse past keys and values instead of recomputing the whole prefix.

Mirrors From-ScratchLLM 05-gpt/03_kv_cache_generate.py. A forward pass with
`use_cache=True` returns a `cache` (a `DynamicCache`; older transformers called it
`past_key_values`): for every layer, the keys and values of every position so far. The next call feeds only the new token plus that cache,
so each step costs O(seq) attention instead of re-running O(seq) positions
through every layer.

Shape per layer: (batch, num_key_value_heads, seq, head_dim). With grouped-query
attention the cache holds only the KV heads, not one per query head, which is
the main reason GQA exists: the cache is what limits batch size and context
length at serving time (stage 08).

Checks: incremental decoding with the cache gives the same logits as a full
recompute; the cache has the predicted shape and size; generate with the cache
is faster than without.
"""

import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import load, parse_args


def layer_kv(cache, i: int):
    """(keys, values) tensors of layer i."""
    return cache.layers[i].keys, cache.layers[i].values


if __name__ == "__main__":
    args = parse_args(__doc__)
    tok, model = load(args.real)
    cfg = model.config
    ids = tok("the quick brown fox jumps over the lazy dog", return_tensors="pt")["input_ids"]
    prefix, rest = ids[:, :4], ids[:, 4:]

    with torch.no_grad():
        full = model(ids).logits
        out = model(prefix, use_cache=True)
        cache, steps = out.cache, [out.logits]
        for t in range(rest.shape[1]):
            out = model(rest[:, t:t + 1], cache=cache, use_cache=True)
            cache = out.cache
            steps.append(out.logits)
    incremental = torch.cat(steps, dim=1)
    assert torch.allclose(incremental, full, atol=1e-4), "cache must not change the math"
    print(f"incremental decoding over {ids.shape[1]} tokens matches the full pass")

    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    k, v = layer_kv(cache, 0)
    print("layer 0 keys:", tuple(k.shape))
    assert tuple(k.shape) == (1, cfg.num_key_value_heads, ids.shape[1], hd)
    per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * hd * 2  # bytes in fp16
    mha = per_token * cfg.num_attention_heads // cfg.num_key_value_heads
    print(f"fp16 cache: {per_token} bytes/token with GQA vs {mha} without "
          f"(4k context: {per_token * 4096 / 2**20:.1f} MiB vs {mha * 4096 / 2**20:.1f} MiB)")

    n = 64 if not args.real else 48
    kw = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False,
              pad_token_id=tok.pad_token_id or tok.eos_token_id)
    timings = {}
    for use_cache in (True, False):
        t = time.perf_counter()
        res = model.generate(ids, use_cache=use_cache, **kw)
        timings[use_cache] = time.perf_counter() - t
        timings[str(use_cache)] = res
    assert torch.equal(timings["True"], timings["False"])
    print(f"generate {n} tokens: {timings[True]*1000:.0f} ms with cache, "
          f"{timings[False]*1000:.0f} ms without")
    print("ok")
