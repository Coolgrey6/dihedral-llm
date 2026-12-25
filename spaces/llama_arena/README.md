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

Side-by-side live comparison on Hugging Face **ZeroGPU**:
- **Left:** `meta-llama/Llama-3.1-8B-Instruct` **FP16** baseline
- **Middle:** **3-bit `E8P`** (`2 KiB` L1-resident `E8P + E8_240` Triton CUDA kernel)
- **Right:** **4-bit `E8P`** (`2 KiB` L1-resident `E8P + E8P` Triton CUDA kernel)

A single frozen model skeleton (embeddings, norms, `lm_head`) stays in CPU RAM and swaps its 224 linear layers cleanly on the GPU between `FP16`, `e8p_3b`, and `e8p_4b` — reporting real per-mode VRAM and `tok/s` on every query.

## Required Space Secrets

1. **`HF_TOKEN`** — Read token from a Hugging Face account with access granted to `meta-llama/Llama-3.1-8B-Instruct` and your private packed repo.
2. **`PACKED_REPO_ID`** — Your private HF model repo created by `scripts/pack_and_upload_llama_hf.py` (e.g. `you-are-ok-enough/llama-3.1-8b-dihedral-e8p-packed`).

## License & Attribution

**Built with Meta Llama 3.1.** Use of `meta-llama/Llama-3.1-8B-Instruct` weights is governed by the Meta Llama 3.1 Community License. The Dihedral-E₈ codebase is AGPL-3.0-or-later at [Coolgrey6/dihedral-llm](https://github.com/Coolgrey6/dihedral-llm).
