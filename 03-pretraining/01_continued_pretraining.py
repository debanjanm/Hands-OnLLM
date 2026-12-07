"""Continued pretraining with `Trainer` — the stage-06 training loop, as a library call.

Mirrors From-ScratchLLM 06-training/06_train_loop.py. Everything that file wired
by hand is a `TrainingArguments` field here:

    hand-written (From-ScratchLLM)          Trainer
    random batches of windows               packed dataset + DataLoader (02-hf-basics/04)
    forward + hand backward                 model(**batch).loss, loss.backward()
    clip global grad norm (03)              max_grad_norm
    warmup + cosine schedule (03)           warmup_steps, lr_scheduler_type="cosine"
    AdamW (02)                              optim="adamw_torch", weight_decay
    checkpoint (05)                         save_strategy, resume_from_checkpoint (unit 03)

"Continued pretraining" means the same next-token objective, starting from a
trained model instead of random weights, on text from a new domain. With
`--real` this starts from SmolLM2 on TinyStories; in smoke mode it trains the
tiny random model on the toy corpus, which is enough to see the loss fall.

The check: eval loss after training is clearly below eval loss before, and
perplexity = exp(loss) falls with it. Like From-ScratchLLM, the smoke "eval"
set overlaps the training text, so this proves the machinery, not generalization.
"""

import math
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import corpus_text, load, packed_dataset, parse_args, quiet_training_args

if __name__ == "__main__":
    args = parse_args(__doc__)
    from transformers import Trainer

    tok, model = load(args.real)
    model.train()
    block = 32 if not args.real else 256
    ds = packed_dataset(tok, corpus_text(args.real), block)
    split = ds.train_test_split(test_size=0.2, seed=0)
    train, test = (ds, ds) if not args.real else (split["train"], split["test"])

    with tempfile.TemporaryDirectory() as out:
        targs = quiet_training_args(
            out,
            num_train_epochs=30 if not args.real else 1,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            learning_rate=3e-3 if not args.real else 5e-5,
            warmup_steps=0.1,  # a float < 1 is a fraction of total steps (old warmup_ratio)
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            max_grad_norm=1.0,
        )
        trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=test)
        before = trainer.evaluate()["eval_loss"]
        result = trainer.train()
        after = trainer.evaluate()["eval_loss"]

    print(f"{result.global_step} steps, train loss {result.training_loss:.3f}")
    print(f"eval loss {before:.3f} -> {after:.3f}   perplexity {math.exp(before):.1f} -> {math.exp(after):.1f}")
    assert after < before - (1.0 if not args.real else 0.0), "training must lower the loss"

    model.eval()
    prompt = tok("the fox", return_tensors="pt")
    out = model.generate(**prompt, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
    print("sample:", repr(tok.decode(out[0])))
    print("ok")
