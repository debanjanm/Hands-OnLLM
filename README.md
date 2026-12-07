# Hands-OnLLM
The practical twin of [From-ScratchLLM](https://github.com/debanjanm/From-ScratchLLM): the same stages, done with the libraries used in practice (Hugging Face transformers, tokenizers, datasets, PEFT, TRL, llama.cpp, vLLM). Each file names the From-ScratchLLM file it mirrors, explains the method, and runs a self-checking demo.

This repo covers the **model**: tokenizers, loading, fine-tuning, alignment, quantization, serving up to an OpenAI-compatible endpoint, and model evaluation. Applications built on top (prompting, RAG, agents, guardrails) live in [Hands-OnGenAI](https://github.com/debanjanm/Hands-OnGenAI).

- `01-tokenizers/` — tokenizer anatomy and offsets, training BPE (matched merge-for-merge against a hand-written loop), chat templates, padding and attention masks
- `02-hf-basics/` — model anatomy mapped to the from-scratch parts, `generate()` decoding, KV cache, `datasets` tokenize-and-pack pipeline
- `Finetune_Encoder_Only_Model_Transformers.ipynb` — fine-tune an encoder-only model (moves into `04-fine-tuning/` as a script)

Roadmap: pretraining, fine-tuning (full, LoRA, QLoRA), instruction tuning, preference tuning (DPO), quantization (GGUF, AWQ), serving, eval. See [PLAN.md](PLAN.md).

## Running

```bash
pip install -r requirements.txt
python 02-hf-basics/03_kv_cache.py          # one unit, tiny offline model
python 02-hf-basics/03_kv_cache.py --real   # same unit with SmolLM2-135M-Instruct from the Hub
./check_all.sh                              # every unit: PASS / SKIP / FAIL
```

By default every unit uses a ~100k-parameter Llama-style model with random weights and a tokenizer trained in a second (`common/tiny.py`), so the whole check runs offline on a laptop CPU. Its text output is gibberish on purpose: the asserts check mechanics (shapes, equivalences, losses), not quality. `--real` swaps in a real model so the output is worth reading. Units that need a CUDA GPU print SKIP elsewhere and run unchanged on a free Colab GPU.
