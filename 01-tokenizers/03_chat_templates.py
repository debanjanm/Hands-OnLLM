"""Chat templates — how a list of messages becomes the one string a model was trained on.

No From-ScratchLLM counterpart: the from-scratch models were never chat models.
It sets up stage 05 (instruction tuning), which depends on every detail here.

A chat model sees plain text. During instruction tuning, each conversation was
rendered with a fixed format, for example ChatML:
    <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n
At inference you must reproduce that format byte for byte, or quality drops
silently. The tokenizer stores the format as a Jinja template
(`tokenizer.chat_template`), and `apply_chat_template` renders it.

Three switches matter:
- `add_generation_prompt=True` appends the opening of the assistant turn, so the
  model's next tokens are the answer rather than a new user turn.
- `tokenize=False` returns the string (to inspect); the default returns ids.
- `return_assistant_tokens_mask=True` marks which tokens the assistant wrote.
  SFT trains only on those (From-ScratchLLM 08-post-training/02_sft.py did this by
  hand). It only works if the template wraps assistant text in
  `{% generation %}` tags, which many Hub templates do not; the tiny template in
  common/tiny.py does.

Pros: one call gives the exact training format for any model.
Cons: templates differ per model family (system prompt support, BOS handling,
whitespace), so prompts are not portable between models.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import load, parse_args

if __name__ == "__main__":
    args = parse_args(__doc__)
    tok, _ = load(args.real)
    chat = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "What does a KV cache store?"},
        {"role": "assistant", "content": "Past keys and values."},
        {"role": "user", "content": "Why?"},
    ]

    text = tok.apply_chat_template(chat, tokenize=False)
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    print(prompt)

    # Every message appears, in order.
    pos = [text.index(m["content"]) for m in chat]
    assert pos == sorted(pos), "messages rendered in order"
    # The generation prompt only adds the assistant header at the end.
    assert prompt.startswith(text) and len(prompt) > len(text)
    tail = prompt[len(text):]
    print("generation prompt adds:", repr(tail))
    assert "assistant" in tail

    # Rendering then tokenizing equals tokenizing in one go.
    ids = tok.apply_chat_template(chat, add_generation_prompt=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    assert ids == tok(prompt, add_special_tokens=False)["input_ids"]

    if not args.real:
        # Assistant mask: exactly the assistant's reply (plus its end marker) is marked.
        out = tok.apply_chat_template(chat[:3], return_dict=True, return_assistant_tokens_mask=True)
        marked = [i for i, m in zip(out["input_ids"], out["assistant_masks"]) if m]
        print("assistant tokens:", repr(tok.decode(marked)))
        assert tok.decode(marked) == chat[2]["content"] + tok.eos_token
        frac = sum(out["assistant_masks"]) / len(out["input_ids"])
        print(f"{frac:.0%} of tokens would get a loss in SFT")
    print("ok")
