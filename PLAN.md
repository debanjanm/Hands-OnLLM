# Hands-OnLLM Plan

Practical LLM track mirroring From-ScratchLLM stage by stage. One numbered folder per stage, one numbered `.py` per unit. Each unit: docstring (what, why, pros/cons, the From-ScratchLLM file it mirrors) and a `__main__` demo with asserts. Smoke mode (default) uses the tiny offline model in `common/tiny.py`; `--real` uses SmolLM2-135M-Instruct. GPU-only units exit 77 (SKIP) without CUDA. `./check_all.sh` runs everything. No CI.

Boundary: this repo stops at the model and an OpenAI-compatible endpoint. Prompting, RAG, agents and guardrails belong to Hands-OnGenAI.

## Status

- [x] `01-tokenizers/` — tokenizer anatomy and offsets; train BPE and match a hand-written loop merge for merge; chat templates and assistant masks; padding, masks, position ids and truncation
- [x] `02-hf-basics/` — model anatomy (param count from config, RMSNorm/SwiGLU by hand); `generate()` vs a hand argmax loop; KV cache equivalence and GQA cache size; `datasets` tokenize, pack and collate
- [ ] `03-pretraining/` — causal LM collator and packing; continued pretraining with `Trainer`; mixed precision, gradient accumulation, checkpoints (mirrors 06-training)
- [ ] `04-fine-tuning/` — full fine-tune; LoRA with PEFT (param count, merge equals unmerged); QLoRA (GPU); encoder classification, from the old notebook (mirrors 08/01_lora, 07/02_bert_mlm)
- [ ] `05-instruction-tuning/` — instruction data and chat formatting; SFT with TRL, loss on responses only; saving, merging and loading adapters (mirrors 08/02_sft)
- [ ] `06-preference-tuning/` — preference data; reward model with TRL; DPO with TRL checked against the hand-written loss; ORPO/KTO note (mirrors 08/03_dpo, 04_rlhf)
- [ ] `07-quantization/` — int8 absmax/zero-point by hand; bitsandbytes 8/4-bit (GPU); GGUF with llama.cpp; AWQ (GPU); perplexity cost of each (ahead of From-ScratchLLM 09-efficiency)
- [ ] `08-serving/` — streaming and batched generation; llama.cpp OpenAI-compatible server; vLLM (GPU); latency and throughput
- [ ] `09-eval/` — sliding-window perplexity; lm-evaluation-harness on a small task; before/after comparison of a fine-tune (ahead of From-ScratchLLM 10-eval)

PPO with TRL is left out: its API keeps changing, and From-ScratchLLM 08/04_rlhf already teaches the idea.

## Notes

- transformers 5.x renamed `past_key_values` to `cache`; units use the new name.
- RoPE models are shift-invariant under left padding; absolute-position models are not (01-tokenizers/04).
