"""Tokenizer anatomy — what a Hugging Face tokenizer returns and why.

Mirrors From-ScratchLLM 01-tokenization/09_byte_level_bpe.py and 11_tiktoken_style_tokenizer.py:
there you wrote encode/decode by hand; here the same ideas sit behind one object.

What to look at:
- `tokenize` gives surface strings, `encode` gives ids, `decode` inverts. Byte-level
  BPE shows a leading space as `Ġ` because it maps every byte to a printable char
  (GPT-2's bytes_to_unicode table) before merging.
- Special tokens (bos, eos, pad, chat markers) are added to the vocab but never
  produced by merges, so user text can't forge them unless `split_special_tokens`
  is off and the literal string appears.
- `return_offsets_mapping` gives each token's (start, end) character span in the
  original text. This is what lets NER, span extraction and highlighting map
  model output back to text; From-ScratchLLM tokenizers did not track it.
- Fast tokenizers (Rust, `tokenizers` library) are what `AutoTokenizer` returns by
  default; they are 10-100x faster than a Python loop and provide offsets.

Pros: one API across every model on the Hub, offsets for free, batched and fast.
Cons: the tokenizer is tied to its model; mixing one model's tokenizer with
another model's weights silently produces garbage.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import load, parse_args

if __name__ == "__main__":
    args = parse_args(__doc__)
    tok, _ = load(args.real)
    text = "The fox jumps over the lazy dog."

    pieces = tok.tokenize(text)
    ids = tok.encode(text, add_special_tokens=False)
    print("pieces:", pieces)
    print("ids:   ", ids)
    assert len(pieces) == len(ids)
    assert tok.convert_tokens_to_ids(pieces) == ids
    assert tok.decode(ids) == text, "byte-level BPE must round-trip exactly"

    # Byte-level: any unicode string round-trips, there is no <unk>.
    weird = "naïve café 🤖 — Σ"
    assert tok.decode(tok.encode(weird, add_special_tokens=False)) == weird
    print("unicode round-trip ok:", weird, "->", len(tok.encode(weird, add_special_tokens=False)), "tokens")

    # Special tokens live in the vocab with fixed ids.
    print("special tokens:", tok.special_tokens_map)
    assert tok.eos_token_id is not None and tok.eos_token in tok.get_vocab()
    marker = tok.eos_token
    assert tok.encode(marker, add_special_tokens=False) == [tok.eos_token_id], "special token is one id"

    # Offsets: each token's character span. Concatenating the spans rebuilds the text.
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = enc["offset_mapping"]
    for tid, (s, e) in list(zip(enc["input_ids"], spans))[:6]:
        print(f"  {tid:>6} {tok.convert_ids_to_tokens(tid)!r:>10} -> text[{s}:{e}] = {text[s:e]!r}")
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    covered = "".join(text[s:e] for s, e in spans)
    assert covered.replace(" ", "") == text.replace(" ", ""), "offsets cover every non-space char"

    print(f"vocab size {len(tok)}; {len(text)} chars -> {len(ids)} tokens "
          f"({len(text) / len(ids):.2f} chars/token)")
    print("ok")
