# Roadmap

## Phase 0 — certificates and smoke tests (this repo)

- Geometry census matches the public counts
- Tiny geometry and baseline train on free GPUs
- Ablation receipts written as `.car.json`

## Phase 1 — TinyStories demonstration

- 8k tokenizer
- matched tiny triple: baseline, Model A, Model B, 4k–20k steps
- module ablations Q / G / C / P, then Model B ladder flags
- generation metrics at 256, 512, and 1024 tokens

Success is better sample efficiency or lower repetition than the matched baseline, not a leaderboard score.

## Phase 2 — small model, still free-tier adjacent

- 49M small pair
- 1024 context after 512 is stable
- optional graph message passing and residual loss
- Hugging Face Space with a Gradio demo

## Phase 3 — broader free data

- FineWeb-Edu sample
- OpenHermes instruction mix
- keep the same ablation protocol

## Phase 4 — beyond free tiers

- one 24–48 GB GPU, 50k–200k steps
- medium ~55–80M model
- lattice KV-cache quantization: store keys/values as E₈ root indices plus residual, using the same 240-codebook
- multi-scale clock embeddings added to RoPE, not only residual gates
- verification receipts for every published checkpoint: config hash, data hash, metric hash

## High-leverage ideas not yet in the default stack

1. **Lattice KV-cache quantization.** After training, assign each cached key/value chunk to a nearest E₈ root in 8-D tiles. This is an inference compression experiment, independent of whether the training bias helps.
2. **Clock-conditioned RoPE.** Scale rotary frequencies by \(\kappa(n)\) or \(\lambda(n)\) so the 14-step clock modulates position, not only residual gain.
3. **Same-sign subgraph features.** Implemented in Model B as message passing on \(A_+\) and \(A_-\). Keep Model A unchanged when comparing.
4. **CAR receipts for samples.** Hash prompt, generation, and checkpoint so a demo page can show provenance.
5. **Leech lattice later.** Only after E₈ ablations are clean. 196,560 minimal vectors will not fit the current soft-assignment kernel without a different search.

## Non-goals

- Claiming that E₈ geometry derives a physical theory
- Reporting unmatched TinyStories losses against public baselines
- Training a 1B+ model on free Colab
