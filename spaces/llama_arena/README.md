---
title: Dihedral-E8 Llama-3.1-8B Live Arena
emoji: 🔷
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
suggested_hardware: zero-a10g
license: llama3.1
pinned: false
---

# Dihedral-E₈ `Llama-3.1-8B-Instruct` Live 3-Column Arena

Side-by-side live comparison on Hugging Face **ZeroGPU** (Pass 5):
- **Left:** `meta-llama/Llama-3.1-8B-Instruct` **FP16** baseline
- **Middle:** **3-bit Block-8 `GPTQ-E8P`** (`2 KiB` L1-resident fused QKV+MLP Triton CUDA kernel, `9.890` PPL)
- **Right:** **4-bit Block-8 `GPTQ-E8P`** (`2 KiB` L1-resident fused QKV+MLP Triton CUDA kernel)
- **Optional KV-Cache toggle:** `FP16 DynamicCache` vs real bit-packed 2-bit / 3-bit `PackedE8KVCache`

A single frozen model skeleton (embeddings, norms, `lm_head`) stays in CPU RAM and swaps its fused linear layers cleanly on the GPU between `FP16`, `e8p_3b_gptq`, and `e8p_4b_gptq` — reporting real per-mode VRAM, KV ratio, and `tok/s` on every query.

## Required Space Secrets

1. **`HF_TOKEN`** — Read token from a Hugging Face account with access granted to `meta-llama/Llama-3.1-8B-Instruct` and your private packed repo.
2. **`PACKED_REPO_ID`** — Your private HF model repo created by `scripts/pack_and_upload_llama_hf.py` (e.g. `you-are-ok-enough/llama-3.1-8b-dihedral-e8p-packed`).

## License & Attribution

**Built with Meta Llama 3.1.** Use of `meta-llama/Llama-3.1-8B-Instruct` weights is governed by the Meta Llama 3.1 Community License. The Dihedral-E₈ codebase is AGPL-3.0-or-later at [Coolgrey6/dihedral-llm](https://github.com/Coolgrey6/dihedral-llm).
