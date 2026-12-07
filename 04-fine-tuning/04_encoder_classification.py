"""Encoder fine-tuning for classification — BERT-style model, new head, Trainer.

Mirrors From-ScratchLLM 07-architectures/02_bert_mlm.py. That file pretrained a
bidirectional encoder with masked-LM. To use one for classification you keep the
encoder, drop the MLM head, and put a fresh linear layer on the first ([CLS])
token's final hidden state. `AutoModelForSequenceClassification` does exactly
that: loading a checkpoint into it reports the classifier weights as "newly
initialized", which is expected.

Pipeline (this replaces the old Finetune_Encoder_Only_Model_Transformers notebook):
1. tokenize with truncation, no padding yet;
2. `DataCollatorWithPadding` pads each batch only to its own longest sequence
   ("dynamic padding"), cheaper than padding everything to the global maximum;
3. Trainer with `compute_metrics` for accuracy on a held-out split.

Smoke mode: a tiny random BERT learns a toy sentiment task (positive and
negative words in template sentences). `--real`: distilbert-base-uncased on
2,000 SST-2 movie-review sentences, which reaches roughly 80-85% accuracy.
The old notebook used GLUE WNLI, where models rarely beat the majority class, so
it couldn't show whether fine-tuning worked.
"""

import pathlib
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import parse_args, quiet_training_args, seed_everything, tiny_tokenizer

POS = ["good", "great", "lovely", "excellent", "fun", "wonderful"]
NEG = ["bad", "awful", "boring", "terrible", "dull", "horrible"]
TEMPLATES = ["the film was {}", "what a {} story", "i found the acting {}", "the ending felt {} to me",
             "honestly a {} evening", "the music was {} and the cast too"]


def toy_sentiment(n: int, seed: int):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        label = rng.randint(0, 1)
        rows.append({"text": rng.choice(TEMPLATES).format(rng.choice(POS if label else NEG)), "label": label})
    return rows


if __name__ == "__main__":
    args = parse_args(__doc__)
    from datasets import Dataset, load_dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertConfig,
                              BertForSequenceClassification, DataCollatorWithPadding, Trainer)

    seed_everything(0)
    if args.real:
        name = "distilbert-base-uncased"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
        raw = load_dataset("glue", "sst2")
        train = raw["train"].shuffle(seed=0).select(range(2000)).rename_column("sentence", "text")
        test = raw["validation"].rename_column("sentence", "text")
        epochs, lr, target = 2, 5e-5, 0.75
    else:
        tok = tiny_tokenizer()
        model = BertForSequenceClassification(BertConfig(
            vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=128, max_position_embeddings=64, num_labels=2, pad_token_id=tok.pad_token_id))
        train, test = Dataset.from_list(toy_sentiment(400, 0)), Dataset.from_list(toy_sentiment(100, 1))
        epochs, lr, target = 5, 1e-3, 0.95

    print("classifier head:", model.classifier)
    enc = lambda b: tok(b["text"], truncation=True, max_length=64)  # noqa: E731
    keep = ["input_ids", "attention_mask", "label"]
    train = train.map(enc, batched=True).select_columns(keep)
    test = test.map(enc, batched=True).select_columns(keep)

    collate = DataCollatorWithPadding(tok)
    batch = collate([train[i] for i in range(4)])
    assert batch["input_ids"].shape[1] == max(len(train[i]["input_ids"]) for i in range(4)), "dynamic padding"

    def accuracy(pred):
        return {"accuracy": float((np.argmax(pred.predictions, -1) == pred.label_ids).mean())}

    with tempfile.TemporaryDirectory() as out:
        trainer = Trainer(model=model, train_dataset=train, eval_dataset=test, data_collator=collate,
                          compute_metrics=accuracy,
                          args=quiet_training_args(out, num_train_epochs=epochs, learning_rate=lr,
                                                   per_device_train_batch_size=16, per_device_eval_batch_size=64))
        before = trainer.evaluate()["eval_accuracy"]
        trainer.train()
        after = trainer.evaluate()["eval_accuracy"]
    print(f"held-out accuracy {before:.1%} -> {after:.1%}")
    assert after >= target, after
    print("ok")
