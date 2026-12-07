"""Full fine-tuning — update every weight on new-domain data, and watch the old domain suffer.

The baseline that From-ScratchLLM 08-post-training/01_lora.py compares LoRA
against. Start from a pretrained model, keep the next-token objective, train all
parameters on a small domain-specific set (here: cooking instructions).

What it costs: gradients and AdamW's two moments for every weight, so roughly
4x the model's memory before activations (weights + grads + 2 moments, all
fp32), and a full-size copy of the model per task.

What it risks: catastrophic forgetting. Nothing in the objective protects what
the model knew, so loss on the original domain rises while the new one falls.
The check asserts both directions. Unit 02 repeats the run with LoRA.

Smoke mode uses `pretrained_tiny()` (the tiny model after a quick pass over the
toy corpus) as its "pretrained" base. `--real` fine-tunes SmolLM2-135M.
"""

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import (CORPUS, DOMAIN_B, load, lm_loss, packed_dataset, parse_args,
                         pretrained_tiny, quiet_training_args)

if __name__ == "__main__":
    args = parse_args(__doc__)
    from transformers import Trainer

    tok, model = load(real=True) if args.real else pretrained_tiny()
    old_before, new_before = lm_loss(model, tok, CORPUS), lm_loss(model, tok, DOMAIN_B)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,} (100%)")
    print(f"memory for weights+grads+AdamW: ~{4 * total * 4 / 2**20:.1f} MiB in fp32")

    with tempfile.TemporaryDirectory() as out:
        Trainer(model=model.train(), train_dataset=packed_dataset(tok, DOMAIN_B * 4, 16),
                args=quiet_training_args(out, num_train_epochs=20, per_device_train_batch_size=8,
                                         learning_rate=2e-3 if not args.real else 5e-5)).train()
    model.eval()
    old_after, new_after = lm_loss(model, tok, CORPUS), lm_loss(model, tok, DOMAIN_B)
    print(f"cooking loss  {new_before:.2f} -> {new_after:.2f}")
    print(f"original loss {old_before:.2f} -> {old_after:.2f}  (forgetting)")
    assert new_after < new_before - 1.0, "fine-tuning must fit the new domain"
    assert old_after > old_before, "full fine-tuning forgets some of the old domain"
    prompt = tok("boil the", return_tensors="pt")
    out = model.generate(**prompt, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
    print("sample:", repr(tok.decode(out[0], skip_special_tokens=True)))
    print("ok")
