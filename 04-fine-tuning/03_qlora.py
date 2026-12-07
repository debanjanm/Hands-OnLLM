"""QLoRA — LoRA on top of a base model stored in 4 bits.

Extends From-ScratchLLM 08-post-training/01_lora.py with the memory trick from
Dettmers et al. (2023). LoRA already froze the base; QLoRA also *compresses*
the frozen base, since it is only ever read:

- NF4 ("4-bit NormalFloat"): 16 levels placed at the quantiles of a normal
  distribution, which suits the bell-shaped weights of trained networks better
  than 16 evenly spaced levels. Weights are quantized in blocks of 64, each with
  its own fp scale (absmax), so one outlier only hurts its own block.
- Double quantization: the per-block scales are themselves quantized to 8 bits,
  saving another ~0.4 bits per weight.
- Compute dtype: each 4-bit block is dequantized on the fly to bf16/fp32 for the
  matmul; the LoRA A and B matrices stay in full precision and get the gradients.

Net effect on a 7B model: ~14 GB of bf16 weights become ~4 GB, so fine-tuning
fits on one consumer GPU. Cost: a small quantization error in the base and
slower matmuls (dequantize on every forward).

bitsandbytes runs on CUDA and, in recent versions, on CPU (slowly); the unit
SKIPs where it can't load. Stage 07 opens up quantization itself.

Checks: Linear layers become 4-bit; memory footprint shrinks; the 4-bit model's
outputs stay close to the original; training the adapter lowers the loss while
the 4-bit base weights stay bit-identical.
"""

import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import (DOMAIN_B, REAL_MODEL, lm_loss, packed_dataset, parse_args, pretrained_tiny,
                         quiet_training_args, skip)

if __name__ == "__main__":
    args = parse_args(__doc__)
    try:
        import bitsandbytes  # noqa: F401
    except Exception as e:  # not installed, or no backend for this platform
        skip(f"bitsandbytes unavailable ({type(e).__name__}); pip install -r requirements-gpu.txt")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer

    compute = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute)
    tmp = tempfile.TemporaryDirectory()
    if args.real:
        src = REAL_MODEL
        tok = AutoTokenizer.from_pretrained(src)
        full = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).eval()
    else:
        tok, full = pretrained_tiny()
        full.save_pretrained(tmp.name)
        src = tmp.name
    try:
        model = AutoModelForCausalLM.from_pretrained(src, quantization_config=bnb,
                                                     device_map="auto" if torch.cuda.is_available() else None)
    except Exception as e:
        skip(f"4-bit load failed on this platform ({type(e).__name__}: {str(e)[:80]})")

    layer = model.model.layers[0].self_attn.q_proj
    print("q_proj is now", type(layer).__name__, "with weight dtype", layer.weight.dtype)
    assert type(layer).__name__ == "Linear4bit"
    fp, q4 = full.get_memory_footprint(), model.get_memory_footprint()
    print(f"memory footprint: {fp / 2**20:.2f} MiB fp32 -> {q4 / 2**20:.2f} MiB 4-bit")
    assert q4 < fp / 2

    probe = tok("chop the onion and fry it", return_tensors="pt")["input_ids"].to(model.device)
    with torch.no_grad():
        ref = full(probe.cpu()).logits
        got = model(probe).logits.float().cpu()
    rel = ((got - ref).norm() / ref.norm()).item()
    print(f"4-bit vs fp32 logits: relative error {rel:.1%}")
    assert rel < 0.2

    before = lm_loss(model, tok, DOMAIN_B)
    frozen = layer.weight.detach().clone()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(r=4 if not args.real else 16, lora_alpha=16,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    with tempfile.TemporaryDirectory() as out:
        Trainer(model=model, train_dataset=packed_dataset(tok, DOMAIN_B * 4, 16),
                args=quiet_training_args(out, num_train_epochs=30 if not args.real else 3,
                                         per_device_train_batch_size=8,
                                         learning_rate=1e-2 if not args.real else 2e-4,
                                         bf16=compute == torch.bfloat16)).train()
    model.eval()
    after = lm_loss(model, tok, DOMAIN_B)
    print(f"cooking loss {before:.2f} -> {after:.2f}")
    assert after < before - 1.0
    assert torch.equal(model.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight, frozen), \
        "the 4-bit base never changes"
    tmp.cleanup()
    print("ok")
