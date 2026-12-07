"""datasets — load, tokenize and pack text into fixed-length training blocks.

Mirrors the data side of From-ScratchLLM 06-training/06_train_loop.py, which
sliced one long numpy array of token ids into windows. The `datasets` library
does the same at scale: data lives in memory-mapped Arrow files, `map` runs a
function over batches (cached on disk, optionally in parallel), and nothing has
to fit in RAM.

Pipeline for causal-LM pretraining (used again in stage 03):
1. tokenize each document, append EOS so documents stay separated;
2. concatenate everything and cut into blocks of `block_size` ("packing"), so no
   compute is wasted on padding;
3. labels = input_ids. The shift by one happens inside the model's loss, not
   here (contrast From-ScratchLLM, where targets were x shifted by one).

The collator `DataCollatorForLanguageModeling(mlm=False)` does the same for
unpacked, padded batches: it copies input_ids to labels and sets padded
positions to -100, the index PyTorch's cross-entropy ignores.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import corpus_text, load, parse_args


def pack(batch, block_size: int):
    ids = [t for doc in batch["input_ids"] for t in doc]
    n = len(ids) // block_size * block_size
    blocks = [ids[i:i + block_size] for i in range(0, n, block_size)]
    return {"input_ids": blocks, "labels": [b[:] for b in blocks]}


if __name__ == "__main__":
    args = parse_args(__doc__)
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling

    tok, _ = load(args.real)
    block = 32 if not args.real else 128
    ds = Dataset.from_dict({"text": corpus_text(args.real)})
    print(ds)

    tokenized = ds.map(lambda b: {"input_ids": [x + [tok.eos_token_id] for x in tok(b["text"])["input_ids"]]},
                       batched=True, remove_columns=["text"])
    total = sum(len(x) for x in tokenized["input_ids"])

    packed = tokenized.map(lambda b: pack(b, block), batched=True, batch_size=len(tokenized),
                           remove_columns=tokenized.column_names)
    print(packed, f"from {total} tokens")
    assert all(len(x) == block for x in packed["input_ids"])
    assert len(packed) == total // block, "only the final partial block is dropped"
    assert packed[0]["labels"] == packed[0]["input_ids"]
    flat = [t for x in tokenized["input_ids"] for t in x]
    assert packed[1]["input_ids"] == flat[block:2 * block], "packing keeps token order"
    eos_in_block = sum(x.count(tok.eos_token_id) for x in packed["input_ids"])
    print(f"{eos_in_block} EOS separators inside packed blocks: documents share blocks")

    split = packed.train_test_split(test_size=0.2, seed=0)
    assert len(split["train"]) + len(split["test"]) == len(packed)

    # The padded alternative: collator masks pads out of the loss.
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    collate = DataCollatorForLanguageModeling(tok, mlm=False)
    batch = collate([{"input_ids": x} for x in tokenized["input_ids"][:4]])
    pads = batch["attention_mask"] == 0
    assert (batch["labels"][pads] == -100).all() and (batch["labels"][~pads] != -100).all()
    print("collator batch:", tuple(batch["input_ids"].shape), f"{int(pads.sum())} pad positions ignored")
    print("ok")
