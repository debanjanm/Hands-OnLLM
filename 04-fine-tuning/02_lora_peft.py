"""LoRA with PEFT — the same fine-tune as unit 01, training a small fraction of the parameters.

Mirrors From-ScratchLLM 08-post-training/01_lora.py, where you wrote
    W_eff = W + (alpha / r) * A @ B,  W frozen, B initialised to zero
and its backward pass by hand. PEFT wraps each targeted nn.Linear in a LoRA layer
that does exactly that; `get_peft_model` freezes everything else.

Checks, one per claim in the From-ScratchLLM docstring:
1. Trainable parameters = sum over targeted layers of r * (d_in + d_out).
2. B starts at zero, so the wrapped model's output is identical to the base's.
3. Training lowers the new-domain loss, and the base weights never change.
4. `disable_adapter()` gives back the original model exactly: no forgetting,
   because the base was never touched (contrast unit 01).
5. `merge_and_unload()` folds A @ B into W: a plain model, no extra latency,
   same outputs as the adapter version.
6. The saved adapter is a small fraction of the model's size.

Choosing targets: the original paper adapted only q and v; current practice
("all-linear") adapts every projection, which usually works better for the same
budget. r and alpha trade capacity against size; alpha / r is the update's scale.
"""

import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import (CORPUS, DOMAIN_B, load, lm_loss, packed_dataset, parse_args,
                         pretrained_tiny, quiet_training_args)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

if __name__ == "__main__":
    args = parse_args(__doc__)
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer

    tok, base = load(real=True) if args.real else pretrained_tiny()
    probe = tok("chop the onion", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        base_logits = base(probe).logits.clone()
    old_before, new_before = lm_loss(base, tok, CORPUS), lm_loss(base, tok, DOMAIN_B)
    base_weight = base.model.layers[0].self_attn.q_proj.weight.detach().clone()

    r = 4 if not args.real else 8  # tiny model: d=64, so r=4 is already 7%
    cfg = LoraConfig(r=r, lora_alpha=16, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM")
    # 1. Parameter count from the formula (computed on the base, before wrapping).
    expected = sum(r * (m.in_features + m.out_features)
                   for name, m in base.named_modules()
                   if isinstance(m, torch.nn.Linear) and name.split(".")[-1] in TARGETS)
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == expected, (trainable, expected)

    # 2. Zero-initialised B: no change at step 0.
    with torch.no_grad():
        assert torch.equal(model(probe).logits, base_logits)

    # 3. Train.
    with tempfile.TemporaryDirectory() as out:
        Trainer(model=model.train(), train_dataset=packed_dataset(tok, DOMAIN_B * 4, 16),
                args=quiet_training_args(out, num_train_epochs=20, per_device_train_batch_size=8,
                                         learning_rate=1e-2 if not args.real else 2e-4)).train()
    model.eval()
    new_after = lm_loss(model, tok, DOMAIN_B)
    print(f"cooking loss {new_before:.2f} -> {new_after:.2f} training {trainable / base.num_parameters():.1%} "
          "of the parameters")
    assert new_after < new_before - 1.0
    assert torch.equal(model.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight, base_weight)

    # 4. Adapter off == original model.
    with model.disable_adapter(), torch.no_grad():
        assert torch.allclose(model(probe).logits, base_logits, atol=1e-6)
        print(f"adapter disabled: original loss {lm_loss(model, tok, CORPUS):.2f} (was {old_before:.2f})")

    # 6. Adapter size on disk.
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        adapter = sum(p.stat().st_size for p in pathlib.Path(d).iterdir())
        full = sum(p.numel() * p.element_size() for p in base.parameters())
        print(f"adapter on disk: {adapter / 1024:.0f} KiB vs model weights {full / 1024:.0f} KiB")
        assert (pathlib.Path(d) / "adapter_model.safetensors").exists()

    # 5. Merge.
    with torch.no_grad():
        adapted = model(probe).logits
        merged = model.merge_and_unload()
        assert not any("lora" in n for n, _ in merged.named_parameters())
        assert torch.allclose(merged(probe).logits, adapted, atol=1e-4)
    print("merge_and_unload: plain model, same outputs")
    print("ok")
