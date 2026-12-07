"""Training knobs — gradient accumulation, LR schedule, clipping and bf16, each checked.

Mirrors From-ScratchLLM 06-training/02_optimizers.py, 03_schedule_clipping.py and
04_mixed_precision.py. Trainer hides these behind flags; this file opens each one.

- Gradient accumulation: run k micro-batches, add their gradients, then take one
  optimizer step. It trades time for memory: batch 8 as 4 x 2 needs a quarter of
  the activation memory. Done right it is exactly the same update; the trap is
  normalization (each micro-loss must be divided by k, or by the token count
  when micro-batches have different numbers of real tokens). Trainer handles this
  with `num_items_in_batch`.
- LR schedule: `get_cosine_schedule_with_warmup` is the From-ScratchLLM
  warmup + cosine curve.
- Clipping: `clip_grad_norm_` rescales all gradients together so their global
  norm is at most max_norm, and returns the norm before clipping (worth logging:
  spikes warn of instability).
- bf16: same exponent range as fp32, fewer mantissa bits. No loss scaling needed
  (unlike fp16, which From-ScratchLLM 04 simulated), half the memory per value.
  On GPU use `bf16=True` in TrainingArguments; here autocast on CPU shows the
  numerical cost.
"""

import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import corpus_text, load, packed_dataset, parse_args, quiet_training_args


def grads(model) -> list[torch.Tensor]:
    return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


if __name__ == "__main__":
    args = parse_args(__doc__)
    from transformers import Trainer, get_cosine_schedule_with_warmup

    tok, model = load(args.real)
    ds = packed_dataset(tok, corpus_text(args.real)[:200], 32)
    batch = torch.tensor(ds["input_ids"][:8])

    # 1. Accumulation by hand: one batch of 8 == four micro-batches of 2, each loss / 4.
    model.zero_grad()
    model(input_ids=batch, labels=batch).loss.backward()
    full = grads(model)
    model.zero_grad()
    for micro in batch.split(2):
        (model(input_ids=micro, labels=micro).loss / 4).backward()
    accum = grads(model)
    worst = max((a - b).abs().max().item() for a, b in zip(full, accum))
    assert worst < 1e-5, worst
    print(f"accumulated gradients match the full batch (max diff {worst:.1e})")

    # 1b. Same through Trainer: batch 8 x 1 step vs batch 2 x accumulate 4.
    final = {}
    for bs, acc in [(8, 1), (2, 4)]:
        _, m = load(args.real)
        with tempfile.TemporaryDirectory() as out:
            t = Trainer(model=m, train_dataset=ds.select(range(16)), args=quiet_training_args(
                out, per_device_train_batch_size=bs, gradient_accumulation_steps=acc,
                max_steps=2, learning_rate=1e-3, lr_scheduler_type="constant"))
            t.train()
        final[(bs, acc)] = torch.cat([p.detach().flatten() for p in m.parameters()])
    drift = (final[(8, 1)] - final[(2, 4)]).abs().max().item()
    print(f"Trainer: 8x1 and 2x4 reach the same weights after 2 steps (max diff {drift:.1e})")
    assert drift < 1e-4

    # 2. Warmup + cosine schedule.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=10, num_training_steps=100)
    lrs = []
    for _ in range(100):
        lrs.append(sched.get_last_lr()[0])
        opt.step(); sched.step()
    assert lrs[0] == 0 and abs(lrs[10] - 1e-3) < 1e-12 and lrs[-1] < 1e-5
    assert all(a <= b for a, b in zip(lrs[:10], lrs[1:11])) and all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
    print("schedule: lr", " ".join(f"{lrs[i]:.1e}" for i in (0, 5, 10, 50, 99)))

    # 3. Clipping by global norm.
    model.zero_grad()
    (model(input_ids=batch, labels=batch).loss * 100).backward()
    pre = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
    post = torch.norm(torch.stack([g.norm() for g in grads(model)])).item()
    print(f"clipping: global norm {pre:.1f} -> {post:.3f}")
    assert pre > 1.0 and abs(post - 1.0) < 1e-3

    # 4. bf16 autocast: close to fp32, half the bytes.
    with torch.no_grad():
        ref = model(batch).logits
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = model(batch).logits.float()
    rel = ((low - ref).norm() / ref.norm()).item()
    print(f"bf16 autocast: relative error {rel:.2%} vs fp32")
    assert rel < 0.05
    fp32 = sum(p.numel() * p.element_size() for p in model.parameters())
    bf16 = sum(p.numel() * 2 for p in model.parameters())
    assert bf16 * 2 == fp32
    print("ok")
