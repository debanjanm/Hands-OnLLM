"""Shared helpers: a tiny tokenizer, a tiny model and a tiny corpus, all built offline.

Every unit in this repo runs in two modes:

- smoke (default): a ~100k-parameter Llama-style model with random weights and a
  byte-level BPE tokenizer trained in under a second on CORPUS below. No network,
  no GPU, a few seconds per unit. The asserts check *mechanics* (shapes, parameter
  counts, equivalences, loss going down), which do not need a good model.
- real (`--real`): SmolLM2-135M-Instruct from the Hugging Face Hub, the same code
  path with a model whose output is worth reading. Asserts that need the tiny
  model's special setup are skipped in this mode.

The tiny model uses the same architecture class (LlamaForCausalLM) as most open
models (Llama, SmolLM, Qwen, Mistral are all close variants), so everything shown
on it transfers unchanged.
"""

import argparse
import os
import random

import numpy as np
import torch

REAL_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

CORPUS = [
    "the quick brown fox jumps over the lazy dog.",
    "the dog barks at the fox and the fox runs away.",
    "a language model predicts the next token from the tokens before it.",
    "tokenizers split text into tokens and map each token to an id.",
    "attention lets every token look at the tokens that came before it.",
    "the transformer block has attention, a feed forward layer and residuals.",
    "fine tuning adapts a pretrained model to a new task with less data.",
    "lora freezes the base weights and learns a small low rank update.",
    "quantization stores weights in fewer bits to save memory.",
    "a kv cache keeps past keys and values so generation is faster.",
    "the model was trained on a large corpus of text from the web.",
    "instruction tuning teaches the model to follow a user request.",
    "preference tuning prefers the chosen answer over the rejected one.",
    "perplexity measures how surprised the model is by held out text.",
    "the cat sat on the mat and the dog sat on the log.",
    "small models are fast to run and easy to study on a laptop.",
    "byte level tokenizers never meet an unknown character.",
    "a chat template turns a list of messages into a single string.",
    "padding makes every sequence in a batch the same length.",
    "the attention mask tells the model which tokens are padding.",
]

# A ChatML-style template, like Qwen's and SmolLM2's. The {% generation %} tags mark
# the assistant's text so `return_assistant_tokens_mask=True` can find it: that is the
# mask SFT uses to train on responses only (stage 05).
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' }}"
    "{% if message['role'] == 'assistant' %}"
    "{% generation %}{{ message['content'] + '<|im_end|>' }}{% endgeneration %}"
    "{% else %}{{ message['content'] + '<|im_end|>' }}{% endif %}"
    "{{ '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]


def parse_args(description: str = "") -> argparse.Namespace:
    """`--real` switches a unit from the tiny offline model to REAL_MODEL."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--real", action="store_true", help=f"use {REAL_MODEL} from the Hub")
    return p.parse_args()


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tiny_tokenizer(vocab_size: int = 400):
    """Byte-level BPE (GPT-2 style) trained on CORPUS, wrapped as a transformers tokenizer."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
        additional_special_tokens=["<|im_start|>"],
    )
    hf.chat_template = CHAT_TEMPLATE
    return hf


def tiny_config(vocab_size: int, **overrides):
    """A 2-layer Llama with grouped-query attention (4 query heads share 2 KV heads)."""
    from transformers import LlamaConfig

    cfg = dict(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    cfg.update(overrides)
    return LlamaConfig(**cfg)


def tiny_model(tokenizer, **overrides):
    from transformers import LlamaForCausalLM

    seed_everything(0)
    cfg = tiny_config(
        len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **overrides,
    )
    return LlamaForCausalLM(cfg).eval()


def load(real: bool = False):
    """Return (tokenizer, model) for the chosen mode, model in eval mode on CPU."""
    if real:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(REAL_MODEL)
        model = AutoModelForCausalLM.from_pretrained(REAL_MODEL, dtype=torch.float32).eval()
        return tok, model
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = tiny_tokenizer()
    return tok, tiny_model(tok)


def corpus_text(real: bool = False) -> list[str]:
    """Training text: CORPUS offline, a slice of TinyStories with --real."""
    if not real:
        return list(CORPUS)
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split="train[:2000]")
    return [t for t in ds["text"] if t.strip()]


SKIP_EXIT = 77  # check_all.sh reports this exit code as SKIP rather than FAIL


def skip(reason: str) -> None:
    """Exit a unit that cannot run here (e.g. needs CUDA), without failing the check."""
    import sys

    print(f"SKIP: {reason}")
    sys.exit(SKIP_EXIT)


def packed_dataset(tok, texts: list[str], block_size: int):
    """Tokenize, append EOS, concatenate, cut into blocks; labels = input_ids (02-hf-basics/04)."""
    from datasets import Dataset

    ids = [t for x in tok(texts)["input_ids"] for t in x + [tok.eos_token_id]]
    n = len(ids) // block_size * block_size
    blocks = [ids[i:i + block_size] for i in range(0, n, block_size)]
    return Dataset.from_dict({"input_ids": blocks, "labels": [b[:] for b in blocks]})


def quiet_training_args(out_dir, **kw):
    """TrainingArguments for short CPU demos: no logging to disk, no reporting, no saving."""
    from transformers import TrainingArguments

    base = dict(output_dir=str(out_dir), report_to=[], save_strategy="no", logging_strategy="no",
                disable_tqdm=True, use_cpu=not torch.cuda.is_available(), seed=0)
    base.update(kw)
    return TrainingArguments(**base)


# A second domain for the fine-tuning stages: short cooking instructions.
DOMAIN_B = [
    "chop the onion and fry it in butter until golden.",
    "boil the pasta in salted water for ten minutes.",
    "whisk the eggs with milk and pour into the pan.",
    "bake the bread at two hundred degrees for half an hour.",
    "stir the sauce gently and season with salt and pepper.",
    "slice the tomatoes and add them to the salad.",
    "simmer the soup on low heat for twenty minutes.",
    "knead the dough until smooth, then let it rest.",
]


def pretrained_tiny(epochs: int = 30):
    """The tiny model after a quick pass over CORPUS: a stand-in for a pretrained base."""
    import tempfile

    from transformers import Trainer

    tok, model = load(real=False)
    with tempfile.TemporaryDirectory() as out:
        Trainer(model=model.train(), train_dataset=packed_dataset(tok, CORPUS, 32),
                args=quiet_training_args(out, num_train_epochs=epochs, per_device_train_batch_size=8,
                                         learning_rate=3e-3, warmup_steps=0.1)).train()
    return tok, model.eval()


def lm_loss(model, tok, texts: list[str]) -> float:
    """Mean next-token loss of `model` on `texts` (one forward per text)."""
    losses = []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt")["input_ids"].to(model.device)
            losses.append(model(input_ids=ids, labels=ids).loss.item())
    return sum(losses) / len(losses)
