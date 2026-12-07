"""generate() — decoding strategies behind one call.

Mirrors From-ScratchLLM 05-gpt/02_sampling.py. There you wrote greedy,
temperature, top-k and top-p by hand. `model.generate` implements the same
strategies as "logits processors" applied to the last position's logits, one step
at a time, and `GenerationConfig` holds the knobs:

    do_sample=False                 greedy (argmax)
    do_sample=True, temperature=T   sample from softmax(logits / T)
    top_k=K                         keep the K most likely tokens
    top_p=P                         keep the smallest set with total probability >= P
    max_new_tokens, eos_token_id    when to stop
    repetition_penalty, num_beams   further options (not covered in From-ScratchLLM)

Checks: generate(greedy) equals a hand-written argmax loop; sampling is
reproducible with a seed; top_k=1 sampling collapses to greedy.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from common.tiny import load, parse_args


def greedy_by_hand(model, ids: torch.Tensor, n: int) -> torch.Tensor:
    """No cache, recompute everything each step: slow but obviously correct."""
    for _ in range(n):
        with torch.no_grad():
            nxt = model(ids).logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids


if __name__ == "__main__":
    args = parse_args(__doc__)
    tok, model = load(args.real)
    n = 12
    prompt = tok.apply_chat_template([{"role": "user", "content": "Name a fast animal."}],
                                     tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    # min_new_tokens keeps the comparison length fixed even if eos is sampled early.
    common = dict(max_new_tokens=n, min_new_tokens=n, pad_token_id=tok.pad_token_id or tok.eos_token_id)

    # In smoke mode the weights are random, so the text is gibberish: only the mechanics are checked.
    greedy = model.generate(ids, do_sample=False, **common)
    print("greedy:", repr(tok.decode(greedy[0, ids.shape[1]:])))
    if not args.real:  # the hand loop has no min_new_tokens, so it may differ once eos wins
        assert torch.equal(greedy, greedy_by_hand(model, ids, n)), "generate == argmax loop"

    torch.manual_seed(1)
    a = model.generate(ids, do_sample=True, temperature=1.0, **common)
    torch.manual_seed(1)
    b = model.generate(ids, do_sample=True, temperature=1.0, **common)
    assert torch.equal(a, b), "same seed, same sample"
    print("sampled:", repr(tok.decode(a[0, ids.shape[1]:])))

    torch.manual_seed(2)
    k1 = model.generate(ids, do_sample=True, top_k=1, **common)
    assert torch.equal(k1, greedy), "top_k=1 leaves only the argmax"

    torch.manual_seed(3)
    many = model.generate(ids, do_sample=True, temperature=1.5, num_return_sequences=4, **common)
    distinct = {tuple(r.tolist()) for r in many}
    print(f"4 samples at T=1.5: {len(distinct)} distinct")
    assert many.shape[0] == 4

    # Scores: what generate saw at each step, after the processors ran.
    out = model.generate(ids, do_sample=False, output_scores=True, return_dict_in_generate=True, **common)
    assert len(out.scores) == n and out.scores[0].shape[-1] == model.config.vocab_size
    assert torch.equal(torch.stack(out.scores, 1).argmax(-1), greedy[:, ids.shape[1]:])
    print("ok")
