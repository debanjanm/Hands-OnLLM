"""Checkpoints — save, reload and resume a run exactly where it stopped.

Mirrors From-ScratchLLM 06-training/05_checkpoint.py. Two different things are
called a checkpoint:

1. `save_pretrained` / `from_pretrained`: the *model* only (config.json +
   model.safetensors). This is what you share or deploy. safetensors is a flat,
   memory-mappable tensor file that, unlike pickle, cannot run code on load.
2. Trainer's `checkpoint-N/` folders: model + optimizer state (AdamW's two
   moments per weight, so about 2x the model again) + LR scheduler + RNG states +
   step counter. This is what lets a crashed or preempted run resume.

The check: a run interrupted at step 3 and resumed from its checkpoint ends with
the same weights as a run that never stopped. That only holds if the optimizer
moments, scheduler position and data order are all restored, which is the point.
"""

import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import corpus_text, load, packed_dataset, parse_args, quiet_training_args


def flat(m) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in m.parameters()])


if __name__ == "__main__":
    args = parse_args(__doc__)
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback

    tok, model = load(args.real)
    ds = packed_dataset(tok, corpus_text(args.real)[:200], 32)
    ids = torch.tensor(ds["input_ids"][:2])

    # 1. Model-only round trip.
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        tok.save_pretrained(d)
        files = sorted(p.name for p in pathlib.Path(d).iterdir())
        print("save_pretrained wrote:", files)
        assert "model.safetensors" in files and "config.json" in files
        again = AutoModelForCausalLM.from_pretrained(d).eval()
        with torch.no_grad():
            assert torch.equal(model(ids).logits, again(ids).logits)
    print("from_pretrained reproduces the logits exactly")

    # 2. Interrupted + resumed == uninterrupted.
    class StopAt(TrainerCallback):
        def __init__(self, step):
            self.step = step

        def on_step_end(self, a, state, control, **kw):
            if state.global_step == self.step:
                control.should_save = True
                control.should_training_stop = True

    def run(out, callbacks=(), resume=None):
        _, m = load(args.real)
        t = Trainer(model=m, train_dataset=ds, callbacks=list(callbacks), args=quiet_training_args(
            out, per_device_train_batch_size=4, max_steps=6, learning_rate=2e-3,
            lr_scheduler_type="linear", warmup_steps=2))
        t.train(resume_from_checkpoint=resume)
        return m

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        straight = flat(run(a))
        run(b, callbacks=[StopAt(3)])
        ckpt = pathlib.Path(b) / "checkpoint-3"
        print("checkpoint-3 holds:", sorted(p.name for p in ckpt.iterdir()))
        assert (ckpt / "optimizer.pt").exists() and (ckpt / "scheduler.pt").exists()
        opt_mb = (ckpt / "optimizer.pt").stat().st_size / 2**20
        model_mb = (ckpt / "model.safetensors").stat().st_size / 2**20
        print(f"optimizer state {opt_mb:.2f} MiB vs model {model_mb:.2f} MiB (AdamW keeps 2 moments)")
        resumed = flat(run(b, resume=str(ckpt)))
    diff = (straight - resumed).abs().max().item()
    print(f"resumed run matches the uninterrupted run (max diff {diff:.1e})")
    assert diff < 1e-5
    print("ok")
