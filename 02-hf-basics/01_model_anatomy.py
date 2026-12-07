"""Model anatomy — every weight in a Llama-style checkpoint, mapped to the from-scratch parts.

Mirrors From-ScratchLLM 02-embeddings, 03-attention, 04-transformer-block and
05-gpt/01_gpt_model.py. `AutoModelForCausalLM` loads a `config.json` (the
hyperparameters) and a `model.safetensors` (a dict from weight name to tensor).
Reading the names is the fastest way to understand any new architecture:

    model.embed_tokens                      token embedding      02-embeddings/01
    layers.N.input_layernorm                RMSNorm (pre-norm)    04-transformer-block/02
    layers.N.self_attn.{q,k,v,o}_proj       multi-head attention  03-attention/03
      k_proj, v_proj narrower than q_proj   grouped-query attn    03-attention/06
      (no weights) rotary_emb               RoPE                  03-attention/04
    layers.N.post_attention_layernorm       RMSNorm               04-transformer-block/02
    layers.N.mlp.{gate,up,down}_proj        SwiGLU MLP            04-transformer-block/03
    model.norm                              final RMSNorm
    lm_head (tied to embed_tokens here)     output projection     05-gpt/01

The checks: the parameter count predicted from the config alone equals the
model's, and RMSNorm and the SwiGLU MLP recomputed by hand match the modules.
"""

import pathlib
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import load, parse_args


def predicted_params(cfg) -> int:
    d, ff, L, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size
    hd = getattr(cfg, "head_dim", None) or d // cfg.num_attention_heads
    q = d * cfg.num_attention_heads * hd
    kv = 2 * d * cfg.num_key_value_heads * hd
    o = cfg.num_attention_heads * hd * d
    mlp = 3 * d * ff
    norms = 2 * d
    head = 0 if cfg.tie_word_embeddings else V * d
    return V * d + L * (q + kv + o + mlp + norms) + d + head


if __name__ == "__main__":
    args = parse_args(__doc__)
    tok, model = load(args.real)
    cfg = model.config
    print(type(model).__name__, {k: getattr(cfg, k) for k in
          ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
           "intermediate_size", "vocab_size", "rope_theta", "tie_word_embeddings"]
          if hasattr(cfg, k)})

    for name, p in list(model.named_parameters())[:12]:
        print(f"  {name:<45} {tuple(p.shape)}")
    print("  ...")

    n = model.num_parameters()
    print(f"parameters: {n:,} (predicted from config: {predicted_params(cfg):,})")
    assert n == predicted_params(cfg)

    if cfg.tie_word_embeddings:
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    layer = model.model.layers[0]
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    assert layer.self_attn.k_proj.out_features == cfg.num_key_value_heads * hd
    print(f"GQA: {cfg.num_attention_heads} query heads share {cfg.num_key_value_heads} KV heads")

    x = torch.randn(1, 5, cfg.hidden_size)
    with torch.no_grad():
        # RMSNorm: x / sqrt(mean(x^2) + eps) * weight. No mean subtraction, no bias.
        norm = layer.input_layernorm
        ours = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * norm.weight
        assert torch.allclose(norm(x), ours, atol=1e-5)
        # SwiGLU: down(silu(gate(x)) * up(x)).
        m = layer.mlp
        ours = m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))
        assert torch.allclose(m(x), ours, atol=1e-5)
    print("RMSNorm and SwiGLU match the hand-written formulas")
    print("ok")
