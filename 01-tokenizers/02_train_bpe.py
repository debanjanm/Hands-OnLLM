"""Train a BPE tokenizer with the `tokenizers` library and check it against a hand-written loop.

Mirrors From-ScratchLLM 01-tokenization/05_bpe_tokenizer.py. That file merged the
most frequent adjacent pair over one long byte string. Real trainers differ in two
ways, both shown here:
1. A pre-tokenizer first splits text into words (here on whitespace), and merges
   never cross a word boundary. Counting is done once per *unique* word, weighted
   by its frequency, which is why training on gigabytes is feasible.
2. The trainer is written in Rust and updates pair counts incrementally instead of
   recounting the corpus after every merge.

The check: the hand-written word-level loop below learns exactly the same merges,
in the same order, as the library. Matching it took one detail the From-Scratch
version could ignore: how ties between equally frequent pairs are broken.

Pros of the library: speed, special tokens, normalizers, saving to tokenizer.json
that any transformers model can load. Cons: the merge rules live in a JSON file,
less obvious than 30 lines of Python.
"""

import pathlib
import sys
import time
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import corpus_text, parse_args


def scratch_bpe(lines: list[str], num_merges: int) -> list[tuple[tuple[str, str], int]]:
    """Word-level BPE as the library does it: returns [(pair, count)] in merge order.

    Tie-break: among equally frequent pairs, the library takes the pair whose token
    ids are smallest, where ids are [UNK], then the alphabet in code-point order,
    then each merged token in the order it was created. We copy that rule.
    """
    words = Counter(w for line in lines for w in line.split())
    splits = {w: list(w) for w in words}
    ids = {t: i for i, t in enumerate(["[UNK]"] + sorted({c for w in words for c in w}))}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for w, freq in words.items():
            sym = splits[w]
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best, count = max(pairs.items(), key=lambda kv: (kv[1], -ids[kv[0][0]], -ids[kv[0][1]]))
        merges.append((best, count))
        ids.setdefault(best[0] + best[1], len(ids))
        for w in words:
            sym, out, i = splits[w], [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1])
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            splits[w] = out
    return merges


def library_bpe(lines: list[str], vocab_size: int):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    alphabet = sorted({c for line in lines for c in line if not c.isspace()})
    trainer = trainers.BpeTrainer(
        vocab_size=len(alphabet) + 1 + vocab_size,  # +1 for [UNK]
        special_tokens=["[UNK]"],
        initial_alphabet=alphabet,
        show_progress=False,
    )
    tok.train_from_iterator(lines, trainer)
    return tok


if __name__ == "__main__":
    args = parse_args(__doc__)
    lines = corpus_text(args.real)
    n = 60

    t = time.perf_counter()
    ours = scratch_bpe(lines, n)
    t_ours = time.perf_counter() - t
    t = time.perf_counter()
    tok = library_bpe(lines, n)
    t_lib = time.perf_counter() - t

    import json
    theirs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
              for m in json.loads(tok.to_str())["model"]["merges"]]
    assert len(theirs) == len(ours) == n, (len(theirs), len(ours))

    for i in range(8):
        print(f"  merge {i+1:>2}: ours {ours[i][0]} x{ours[i][1]:<3} library {theirs[i]}")
    same = sum(o[0] == t for o, t in zip(ours, theirs))
    print(f"{same}/{n} merges identical")
    assert [p for p, _ in ours] == theirs, "same counts + same tie-break => same merges"

    sample = lines[0]
    enc = tok.encode(sample)
    print("encoded:", enc.tokens)
    assert "".join(enc.tokens) == sample.replace(" ", "")
    print(f"scratch loop {t_ours*1000:.1f} ms, library {t_lib*1000:.1f} ms on {len(lines)} lines")

    out = pathlib.Path(__file__).with_name("tokenizer.json")
    tok.save(str(out))
    from transformers import PreTrainedTokenizerFast
    reloaded = PreTrainedTokenizerFast(tokenizer_file=str(out))
    assert reloaded.tokenize(sample) == enc.tokens, "tokenizer.json is the portable artifact"
    out.unlink()
    print("ok")
