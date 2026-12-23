# Controlled Evaluation of E₈ Lattice, 600-Cell, and Discrete-Clock Inductive Biases in Autoregressive Transformers

**Author:** Donnie Bugden · DihedralCore Research  
**Date:** December 2026  

---

## Abstract

We study **Dihedral-E₈**, a set of discrete-geometry modules built from the 240-root E₈ lattice, the 120-vertex 600-cell, and a 14-step dihedral clock. We test them against exact parameter-matched controls in three settings.

1. **From scratch on TinyStories (29.4M params):** the full stack reaches validation loss `1.5382`. A parameter-matched vanilla transformer reaches `1.5395`, so the gain comes from parameter count.
2. **From scratch on E₈ root-graph random walks (1.33M params, 3 seeds):** the full stack beats the matched baseline by **−0.0893 nats (>17σ)**, cutting excess KL above the entropy floor by **33.2%**.
3. **As zero-initialized residual adapters on pretrained Qwen2.5-1.5B-Instruct (1.38M trainable params, 0.09%):** both the E₈ adapter and the parameter-matched control raise GSM8K exact accuracy from `28.0%` to about `47%` on 200 test problems (`47.5%` vs `46.5%`, within sampling noise).

The geometry helps on data that has its structure. On general English and math, at matched parameter count, it is neutral.

---

## 1. Architecture & Tested Variants

From-scratch models share a pre-norm SwiGLU causal decoder backbone (RMSNorm, RoPE, tied embeddings, dropout 0.0).

- **Baseline (22,026,624 params):** `configs/tiny_baseline.yaml`.
- **Model A (23,344,664 params):** `configs/tiny_geometry.yaml`. Soft E₈ quantizer (STE), geometric attention bias, fold weights, 14-step clock gate.
- **Model B (29,436,544 params):** `configs/tiny_model_b.yaml`. Model A plus χ and 16-crossing attention biases, same-sign E₈ message passing, 600-cell message passing, window-axis cycling, hinge gating, phonon/phason splitting, and `ClockRoPE`.
- **Param-Matched Baseline (29,436,288 params):** `configs/tiny_param_matched_baseline.yaml`. Vanilla control with `d_ff=2340`, within 256 params of Model B (0.001%).
- **Light Geometry (22,023,792 params):** `configs/tiny_light_geom.yaml`. `ClockRoPE`, χ/crossing bias, `WindowCycle`, and `ClockGate` at `d_ff=1525`.
- **Pass 2 adapters:** rank-16 residual adapters on every decoder layer of Qwen2.5-1.5B-Instruct. The E₈ adapter and control each have 1,383,452 trainable params. Code: `src/dihedral_llm/adapters/e8_adapter.py`.

---

## 2. Pipeline Verification (Double-Label-Shift Fix)

Initial runs yielded `val_loss = 2.37–2.53` (perplexity `10.7–12.5`) because `PackedTokenStream` shifted targets by one token and `DihedralForCausalLM.forward()` shifted them again, so models predicted two tokens ahead. Setting `labels = x.clone()` in `datasets.py` gives exact next-token cross-entropy and lowers TinyStories `val_loss` to `1.54–1.59` (perplexity `4.66–4.89`).

---

## 3. Results

### 3.1 TinyStories, from scratch (4,000 steps, Kaggle T4 x2)

| Model | Params | T4 Time | Final `val_loss` | Perplexity | Δ vs 22M Base |
|---|---:|---:|---:|---:|---:|
| Baseline | 22,026,624 | ~30 min | 1.5878 | 4.89 | — |
| Model A (Founding) | 23,344,664 | ~83 min | 1.5872 | 4.89 | −0.0006 |
| Param-Matched Baseline | 29,436,288 | ~38 min | 1.5395 | 4.66 | −0.0483 |
| Model B (Full Ladder) | 29,436,544 | ~118 min | 1.5382 | 4.66 | −0.0496 |

At equal parameter count (29.4M), Model B and the param-matched baseline are indistinguishable (`1.5382` vs `1.5395`, Δ = `0.0013` nats). About 97.5% of Model B's gain over the 22M baseline is explained by its extra 7.4M parameters, at ~3.1× the training time.

### 3.2 Algorithmic and length-extrapolation tasks (3 seeds, parameter-matched)

- **Modular running sum (mod 8, 1,000 steps, ~1.05M params):** 100.0% in-distribution at `L=24`. All models collapse near 12.5% chance at `L=48` (`12.8% / 14.1% / 13.2%`) and `L=72` (`12.8% / 13.2% / 12.7%`).
- **Associative KV recall (1,000 steps, ~1.05M params):** `L=12` (`20.2% / 19.0% / 19.5%`), `L=24` (`17.7% / 17.4% / 18.2%`), `L=36` (`15.0% / 17.7% / 15.5%`). All within ~1σ.
- **Sequence copy (1,000 steps, ~1.05M params):** 100.0% at `L=16`. All collapse near 6.25% chance at `L=32` (`6.1% / 5.9% / 5.7%`) and `L=48` (`7.3% / 7.2% / 7.2%`).
- **Period-14 extrapolation (300 steps, 1.30M params, `L=64 → 256`):** baseline RoPE reaches 100.0% through 4× length. `clock_rope` 98.8%, `full_geom` 99.2%.

### 3.3 Planted E₈ root-graph random walks (3 seeds, 1.33M param-matched)

Uniform random walks on the 240-node, 56-regular E₈ root graph (floor `ln(56) = 4.0254` nats, 300 steps, batch 64):

| Model | Params | `val_loss` (mean ± sd) | Excess KL over `ln(56)` | Relative KL Change |
|---|---:|---:|---:|---:|
| `baseline` | 1,332,352 | `4.2942 ± 0.0031` | +0.2688 nats | — |
| `clock_rope` | 1,332,352 | `4.2989 ± 0.0032` | +0.2735 nats | +1.7% |
| **`full_geom` (Model B)** | **1,332,440** | **`4.2049 ± 0.0050`** | **+0.1795 nats** | **−33.2% (>17σ)** |

### 3.4 Pretrained LLM: Qwen2.5-1.5B-Instruct on GSM8K (Pass 2)

Zero-initialized rank-16 residual adapters on every decoder layer. Each adapter set has 1,383,452 trainable params (0.0895% of 1.545B). Trained 400 steps on GSM8K train (`grad_accum=4`, `lr=3e-4 → 3e-5`, fp16 autocast, Kaggle T4). Answer loss on 100 test problems. Exact accuracy on the first 200 test problems, greedy decoding.

| Variant | Trainable Params | Train Time | Answer Loss (n=100) | Exact Acc (n=200) |
|---|---:|---:|---:|---:|
| Untouched base | 0 | — | 0.8286 | 28.0% (56/200) |
| Control adapter (param-matched) | 1,383,452 | 6.9 min | 0.4172 | 46.5% (93/200) |
| **Dihedral-E₈ adapter** | 1,383,452 | 8.1 min | 0.4173 | **47.5% (95/200)** |

The E₈ adapter is 2 problems ahead of the control. At n=200 the standard error is ~3.5 points, so this is not significant. **We do not claim the E₈ adapter beats the control on GSM8K.** An earlier n=40 sample showed a 5-point lead, which did not hold on the larger test.

---

## 4. Discussion

1. **General English (TinyStories, from scratch):** at matched parameter count the E₈/ladder modules tie the vanilla transformer, at ~3× the compute.
2. **General math (GSM8K, pretrained Qwen2.5-1.5B adapters):** E₈ and control adapters tie at this sample size. Both add about 18–19 points over the untouched model.
3. **Lattice-structured data (E₈ root-graph walks, from scratch):** the full stack gives a large, reproducible sample-efficiency win (−33.2% excess KL) at identical parameter count.

**Open question:** whether an E₈ adapter helps a pretrained LLM on data with E₈ structure. This has not been tested. The Qwen runs used GSM8K, which has no lattice structure, and the lattice-walk experiments used small from-scratch models.

---

## 5. Reproducibility

Configs: `configs/tiny_*.yaml`. Scripts: `scripts/bench_geometry.py`, `scripts/bench_planted.py`, `scripts/train_pass2_adapter.py`. Results: `BENCHMARK_RESULTS.md`. Pass 2 adapter weights and summary: `artifacts/pass2_qwen15b_gsm8k/`.
