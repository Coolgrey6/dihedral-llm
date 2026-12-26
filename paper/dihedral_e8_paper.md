# Controlled Evaluation of E₈ Lattice, 600-Cell, and Discrete-Clock Inductive Biases in Autoregressive Transformers

**Author:** Donnie Bugden · DihedralCore Research  
**Date:** December 2026  

---

## Abstract

We study **Dihedral-E₈**, a set of discrete-geometry modules built from the 240-root E₈ lattice, the 120-vertex 600-cell, and a 14-step dihedral clock. We test them against exact parameter-matched controls in three settings.

1. **From scratch on TinyStories (29.4M params):** the full stack reaches validation loss `1.5382`. A parameter-matched vanilla transformer reaches `1.5395`, so the gain comes from parameter count.
2. **From scratch on E₈ root-graph random walks (1.33M params, 3 seeds):** the full stack beats the matched baseline by **−0.0893 nats (>17σ)**, cutting excess KL above the entropy floor by **33.2%**.
3. **As zero-initialized residual adapters on pretrained Qwen2.5-1.5B-Instruct (1.38M trainable params, 0.09%):** both the E₈ adapter and the parameter-matched control raise GSM8K exact accuracy from `28.0%` to about `47%` on 200 test problems (`47.5%` vs `46.5%`, within sampling noise).
4. **As calibration-free zero-shot $O(8)$ lattice quantization on Qwen2.5-1.5B & 3B (Pass 3):** replacing dense softmax layers with the exact Conway–Sloane $O(8)$ E₈ decoder and E₈ theta-series bit caps strictly beats bit-, rotation-, and scale-matched scalar controls on **both linear weights and KIVI-layout KV-caches**, and the margin widens from `1.5B` to `3B`. At 2-bit KV-cache, E₈ cuts excess perplexity degradation vs Hadamard-rotated scalar by **−48.2%** on `1.5B` (`10.994` vs `13.090`, **+9.0 pts GSM8K** at `30.5%` vs `21.5%`) and **−55.0%** on `3B` (`9.355` vs `11.445`). On `3B` weights (`n=200` GSM8K), 4-bit E₈ hits **`46.5%`** (FP16 `47.0%`, `rot_scalar` `41.5%`, `−57.2%` excess PPL), and 3-bit E₈ (`18.754` PPL, **`41.0%` GSM8K**) is the only zero-shot RTN method that stays coherent (`rot_scalar` `113.659`, `scalar` `119,691.0`).

Inside dense continuous layers, E₈ is neutral on general English and math. Where 8D sphere packing is mathematically optimal — **low-bit quantization of weights and KV-caches** — it delivers large, consistent, calibration-free wins over strong controls.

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

The E₈ adapter is 2 problems ahead of the control. At n=200 the standard error is ~3.5 points, so this is not significant. **We do not claim the E₈ adapter beats the control on GSM8K.** An earlier n=40 sample showed a 5-point lead, which did not hold on the larger test. On the 30-prompt live Arena drift check (`arena_results.csv`), both adapters scored `18/20` math (base `15/20`) and `8/9` general (base `8/9`).

### 3.5 Pass 3: Zero-Shot $O(8)$ E₈ Lattice Quantization (`Qwen2.5-1.5B` & `3B`)

Exact branchless Conway–Sloane $O(8)$ nearest-point decoding on $E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$ with strict finite-rate theta-series ball caps ($\|\mathbf{q}\|^2 \le 2K(b)$, codebook $\le 2^{8b}$). Every baseline shares identical group size, bit budget, Randomized Walsh-Hadamard Transform (`RHT`), scale refinement (weights), and KIVI layout + sink preservation (KV-cache). Results are simulated (fake) quantization with zero calibration data and zero training.

**Qwen2.5-1.5B Linear Weights (`1.31B` params, `G=64`, 6-point MSE `refine_scale=True`):**
- FP16: PPL `11.663` · GSM8K `44.5%` (89/200)
- 4-bit: `scalar` `15.029` (`28.5%`) · `rot_scalar` `13.013` (`40.0%`) · **E₈ `12.700` (−23.2% excess PPL vs `rot_scalar`, `40.0%`)**
- 3-bit: `scalar` `68.721` (`0.5%`) · `rot_scalar` `18.707` (`27.0%`) · **E₈ `16.151` (−36.3% excess PPL vs `rot_scalar`, `29.5%`)**
- 2-bit: `scalar` `99,671.4` · `rot_scalar` `604.5` · **E₈ `215.8`** (2.8× lower PPL than `rot_scalar`; GSM8K skipped at PPL > 100)

**Qwen2.5-1.5B KIVI-Layout KV-Cache (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`):**
- FP16: PPL `8.740` · GSM8K `44.5%` (89/200)
- 4-bit: `scalar` `9.154` (`38.5%`) · `rot_scalar` `8.872` (`43.0%`) · **E₈ `8.831` (−31.1% excess PPL vs `rot_scalar`, `42.5%`)**
- 3-bit: `scalar` `10.247` (`31.0%`) · `rot_scalar` `9.351` (`38.5%`) · **E₈ `9.065` (−46.8% excess PPL vs `rot_scalar`, `40.0%`)**
- 2-bit: `scalar` `44.995` (`1.0%`) · `rot_scalar` `13.090` (`21.5%`) · **E₈ `10.994` (−48.2% excess PPL vs `rot_scalar`, `30.5%`)**

**Qwen2.5-3B Linear Weights (`2.77B` params, `G=64`, 6-point MSE `refine_scale=True`, `n=200` GSM8K):**
- FP16: PPL `10.534` · GSM8K `47.0%` (94/200)
- 4-bit: `scalar` `13.909` (`39.0%`) · `rot_scalar` `12.317` (`41.5%`) · **E₈ `11.298` (−57.2% excess PPL vs `rot_scalar`, `46.5%` / 93/200)**
- 3-bit: `scalar` `119,691.0` · `rot_scalar` `113.659` · **E₈ `18.754` (6.1× lower PPL, `41.0%` / 82/200 — only coherent 3-bit method)**
- 2-bit: all three RTN methods collapse without calibration (`149.4M` / `149.8K` / `306.1K`).

**Qwen2.5-3B KIVI-Layout KV-Cache WikiText-2 PPL (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`):**
- FP16: `7.642`
- 4-bit: `scalar` `7.913` · `rot_scalar` `7.735` · **E₈ `7.702` (−35.4% excess PPL)**
- 3-bit: `scalar` `8.685` · `rot_scalar` `8.076` · **E₈ `7.862` (−49.4% excess PPL, beats 4-bit `scalar`)**
- 2-bit: `scalar` `28.449` · `rot_scalar` `11.445` · **E₈ `9.355` (−55.0% excess PPL vs `rot_scalar`)**

**Meta `Llama-3.1-8B-Instruct` Linear Weights (`G=64`, `refine_scale=True`, 32 chunks × 512 tokens, zero calibration):**
- FP16: `9.072`
- 4-bit: `scalar` `26.177` · `rot_scalar` `9.782` · **E₈ `9.473` (−43.5% excess PPL vs `rot_scalar`, −97.7% vs `scalar`)**
- 3-bit: `scalar` `39,723.077` · `rot_scalar` `13.568` · **E₈ `11.416` (−47.9% excess PPL vs `rot_scalar`; beats 4-bit `scalar` `26.177` by >2.2×)**
- 2-bit: `scalar` `197,281.685` · `rot_scalar` `522.603` · **E₈ `179.325` (2.9× lower PPL vs `rot_scalar`; all uncalibrated 2-bit RTN still >100)**

**Meta `Llama-3.1-8B-Instruct` KIVI-Layout KV-Cache (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`):**
- FP16: `6.937`
- 4-bit: `scalar` `7.047` · **`rot_scalar` `6.984`** · E₈ `6.985` (honest tie at lossless floor)
- 3-bit: `scalar` `7.214` · `rot_scalar` `7.134` · **E₈ `7.082` (−26.4% excess PPL vs `rot_scalar`, −47.7% vs `scalar`)**
- 2-bit: `scalar` `8.626` · `rot_scalar` `8.057` · **E₈ `7.722` (−29.9% excess PPL vs `rot_scalar`, −53.5% vs `scalar`)**

### 3.6 Real Hardware-Measured Packed `E8P` Triton Kernel (`Llama-3.1-8B` & `Qwen2.5-1.5B`)

To move beyond simulated quantization, we implemented a 2 KiB L1-resident `E8P` + Residual-E₈ codec (`e8p_codec.py`) and fused Triton CUDA decode-GEMV kernel (`e8p_triton.py`) with non-unrolled loop bounds to avoid register spills. On `11008×4096` single-layer `M=1` decode (`Qwen2.5-1.5B` run, commit `6e132e1`), `e8p` ran **6.3× faster** than our earlier online Conway–Sloane Voronoi Triton kernel (`2.184 ms → 0.347 ms`, **`1.00×` cuBLAS FP16** at `7.11×` smaller weight size); `e8_3b` reached `0.371 ms` (`0.94×` FP16) and `e8_4b` reached `0.418 ms` (`0.83×` FP16).

On `meta-llama/Llama-3.1-8B-Instruct` (Kaggle 2× NVIDIA Tesla T4, `codec=e8p`, `G=64`, commit `540c781`, 128 tokens × 2 runs, NVML total GPU power across active GPUs):
- **`fp16`:** **2 GPUs** (OOMs on 1× 15GB T4) · `15,324.8 MB` alloc (`15,368.1 MB` peak) · `14.6 tok/s` · `122.6 W` · `8.374 J/token` (`2.326 Wh/1K tok`)
- **`e8_3b` (`E8P + E8_240`):** **1 GPU (2× fewer GPUs)** · **`4,782.7 MB` alloc (`3.20×` less)** (`4,902.1 MB` peak) · `9.2 tok/s` · **`66.9 W` (−45.4%)** · **`7.303 J/token` (−12.8% real GPU energy)** (`2.029 Wh/1K tok`; 224 layers packed in `164.7s`)
- **`e8_4b` (`E8P + E8P`):** **1 GPU (2× fewer GPUs)** · **`5,589.2 MB` alloc (`2.74×` less)** (`5,705.2 MB` peak) · `8.7 tok/s` · **`66.7 W` (−45.6%)** · **`7.693 J/token` (−8.1% real GPU energy)** (`2.137 Wh/1K tok`; 224 layers packed in `284.6s`)
- Single-layer `14336×4096` MLP (`M=1`): `fp16` `0.451 ms` (`112.00 MB`, `260.6 GB/s`) · `e8_3b` **`0.493 ms` (`0.91×` FP16 at `22.75 MB`, `4.92×` smaller)** · `e8_4b` `0.564 ms` (`0.80×` FP16 at `29.75 MB`, `3.76×` smaller).
- Coherent outputs: `e8_3b` (*"Optimal sphere packing in 8 dimensions is a mathematical concept that refers to the most efficient way to pack spheres in a space with 8 d..."*); `e8_4b` (*"In 8 dimensions, the optimal sphere packing problem is solved by the E8 lattice. The E8 lattice is a lattice in 8-dimensional space t..."*).

On `Qwen/Qwen2.5-1.5B-Instruct` (1× Tesla T4, 128 tokens × 3 runs, commit `6e132e1`): `fp16` `2,953.5 MB` / `26.5 tok/s` / `65.2 W` / `2.464 J/tok`; `e8_2b` **`813.8 MB` (`3.63×` less)** / `12.6 tok/s` / **`43.8 W` (−32.8%)** / `3.467 J/tok`; `e8_3b` **`982.8 MB` (`3.01×` less)** / `12.6 tok/s` / **`47.3 W` (−27.5%)** / `3.766 J/tok`; `e8_4b` **`1,164.1 MB` (`2.54×` less)** / `12.5 tok/s` / **`48.4 W` (−25.8%)** / `3.861 J/tok`. **Honest note:** on small `1.5B` models that already fit on 1× T4 in FP16, Python dispatch and per-layer Triton kernel launch overhead cap single-stream `tok/s` (`12.6 vs 26.5`), raising `J/token` despite ~26–33% lower live GPU wattage; energy flips strongly positive once models cross single-GPU VRAM capacity (`Llama-3.1-8B`: 2→1 GPU, **−12.8% J/token** at 3-bit, **−8.1%** at 4-bit).

**Block-8 Hessian-Calibrated `GPTQ + E8P` (`meta-llama/Llama-3.1-8B-Instruct`, 3-bit, `G=64`, `damp=0.01`, `64 × 512` WikiText-2 train calib):**
Applying exact Block-8 Cholesky error feedback in the RHT-rotated domain (`e8p_gptq.py`, outputting standard `E8P` layers with zero runtime overhead) cut Hessian quantization error by **`−69.11%`** across all 224 layers (up to **`−88.8%`** on layer 2), dropping WikiText-2 test PPL (`32 × 512` chunks, `FP16 = 9.072`) from `11.416` (3-bit RTN) to **`9.890`** (`−81.8%` excess PPL vs 3-bit `rot_scalar` `13.568`, `−65.1%` vs 3-bit E₈ RTN, beats 4-bit `scalar` `26.177` by `2.6×`, virtually matches 4-bit `rot_scalar` `9.782` at 25% less memory). Live 1× T4 VRAM: **`4,763.2 MB`** (`2,704.0 MB` packed weights, `4.923×`); eliminated both 3-bit chat-template refusals (`sphere_packing` 160 tok / `7.314 J/tok`, `general_history` 160 tok / `7.340 J/tok`, `math_word_problem` 149 tok / `7.350 J/tok`).

### 3.7 Pass 5: Fused QKV+MLP `E8P`, Real Bit-Packed `PackedE8KVCache`, Fused KV Attention & Sub-2-Bit Block-8 GPTQ (`405d59c` / `7b43f1c` / `7fa7341`)

1. **Zero-Copy QKV + Gate/Up Fusion & `BLOCK_N=128` Coalescing (`Llama-3.1-8B-Instruct`, 2× T4 NVML):** Cutting packed linear modules `224 → 128` (`−42.9%` fewer Triton launches & RHTs per token, `e8_fused.py`) and aligning `BLOCK_N=128` cache lines with dynamic `split_k` accelerated single-layer `down_proj` (`4096×14336`) to **`0.368 ms` (`1.23×` faster than cuBLAS FP16 `0.454 ms`)** at 3-bit and **`0.387 ms` (`1.17×` faster)** at 4-bit, and `gate`/`up` (`14336×4096`) to **`0.410 ms` (`1.10×`)** / **`0.421 ms` (`1.07×`)**. End-to-end 1× T4 decode jumped from `9.2 / 8.7 tok/s` to **`12.92 tok/s` (3-bit fused, `4,788.4 MB`, `66.5 W`, `5.146 J/tok` = `−36.8%` vs 2× T4 FP16 `8.146 J/tok`)** and **`12.98 tok/s` (4-bit fused, `5,583.1 MB`, `66.3 W`, `5.102 J/tok` = `−37.4%` vs FP16)** — reaching **`88.4%` of 2× T4 FP16 throughput on a single T4 GPU**.
2. **Real Bit-Packed `PackedE8KVCache` & Fused Zero-Materialization KV Attention (`Llama-3.1-8B`):** Real `uint16` / `uint16+uint8` KIVI storage (`e8_kv_packed.py`) cuts allocated GPU KV memory **`6.03×`** at 8K (`1,024.0 → 169.8 MB`, 2-bit; `6.06×` at 16K) and **`4.38×`** at 8K (`233.7 MB`, 3-bit, adding `+0.606` PPL on unrefined 3-bit fused weights). Factoring the orthogonal inverse RHT outside `Q·K^T` and `P·V` (`e8_kv_triton.py`, `31/31` CUDA tests passed) eliminates FP16 K/V materialization, hitting `1.364 / 1.337 ms` (`0.85×–0.87×` of FP16 SDPA `1.160 ms`) at 16K with a **`2.5×–3.4×` flatter bandwidth slope** from `8K → 16K` (bounded at short 1K–8K contexts by a `~1.0 ms` eager-Python launch floor).
3. **Unified Block-8 GPTQ Head-to-Head (`Qwen/Qwen2.5-3B-Instruct`, 64 calib / 32 test, `FP16 = 10.343`):** `gptq_e8p_3b` (`3.25` bpp) hits **`11.381`** (`−88.6%` H-err); `gptq_e8p_2b` (`2.25` bpp) hits **`14.720`** (`−92.0%` H-err), **beating matched `gptq_rot_scalar_2b` (`16.633`) by `−30.4%` excess PPL**; `gptq_e8s_1.75b` hits **`17.614`** at exact **`2.000` total bpp** (`8.00×` true cut); and `gptq_e8s_1.50b` (`1.750` total bpp) hits **`25.679`** (`−94.6%` H-err), **beating matched `gptq_bitnet_1.585b` (`28.150` at `1.835` bpp) by `−13.9%` excess PPL using fewer bits**.

---

## 4. Discussion

1. **General English (TinyStories, from scratch):** at matched parameter count the E₈/ladder modules tie the vanilla transformer, at ~3× the compute.
2. **General math (GSM8K, pretrained Qwen2.5-1.5B adapters):** E₈ and control adapters tie at this sample size. Both add about 18–19 points over the untouched model.
3. **Lattice-structured data (E₈ root-graph walks, from scratch):** the full stack gives a large, reproducible sample-efficiency win (−33.2% excess KL) at identical parameter count.
4. **Zero-shot LLM quantization (Pass 3, `Qwen2.5-1.5B` / `3B` & `Llama-3.1-8B`):** putting exact $O(8)$ Conway–Sloane E₈ lattice decoding where 8D sphere packing is provably optimal generalizes across both Alibaba Qwen2.5 (`qkv_bias=True`) and Meta `Llama-3.1-8B` (`qkv_bias=False`), yielding clean calibration-free wins over strong Hadamard-rotated controls on linear weights and sub-4-bit KIVI KV-caches.
5. **Hardware-measured Pass 5 fused `E8P`/`E8S` stack (`Llama-3.1-8B` & `Qwen2.5-3B`):** Combining `BLOCK_N=128` cache-line coalescing (`down_proj` `1.23×` faster than FP16) with zero-copy QKV+MLP fusion (`−42.9%` launches) raises 1× T4 `Llama-3.1-8B` throughput to `12.92–12.98 tok/s` (`88.4%` of 2× T4 FP16) and deepens real NVML energy savings to **`−36.8%` (`5.146 J/tok`)** at 3-bit and **`−37.4%` (`5.102 J/tok`)** at 4-bit. Real bit-packed `PackedE8KVCache` delivers `6.03×–6.06×` (2-bit) and `4.38×–4.40×` (3-bit) real GPU KV VRAM compression, and unified Block-8 GPTQ beats matched GPTQ controls at both 2.00-bit (`−30.4%` excess PPL vs `rot_scalar`) and 1.50-bit (`−13.9%` excess PPL vs 1.585-bit BitNet with fewer bits).

**Next engineering steps:** wrap `packed_e8p_kv_attention` in CUDA graphs / C++ dispatch to remove the `~1.0 ms` short-context Python launch floor, benchmark batched throughput on A100/H100/L40S, integrate into `vLLM`/FlashAttention, and evaluate 70B-class models.

---

## 5. Reproducibility

Configs: `configs/tiny_*.yaml`. Scripts: `scripts/bench_geometry.py`, `scripts/bench_planted.py`, `scripts/train_pass2_adapter.py`, `scripts/bench_e8_quant.py`, `scripts/bench_e8_kernel.py`, `scripts/capture_llama_demo.py`, `scripts/bench_e8p_gptq.py`, `scripts/bench_pass5.py`, `scripts/dihedral_serve.py`, `scripts/pack_and_upload_llama_hf.py`. Quantization & kernel modules: `src/dihedral_llm/quant/e8_quant.py`, `e8_packed.py`, `e8_triton.py`, `e8p_codec.py`, `e8p_triton.py`, `e8s_codec.py`, `e8_fused.py`, `e8_kv_packed.py`, `e8_kv_triton.py`, `e8p_gptq.py`. HF ZeroGPU Space: `spaces/llama_arena/app.py`. Tests: `tests/test_e8_quant.py`, `tests/test_e8_packed.py`, `tests/test_e8p_kernel.py`, `tests/test_e8p_gptq.py`, `tests/test_e8s_codec.py`, `tests/test_pass5.py`. Kaggle suite: `notebooks/kaggle_e8_quant_bench.ipynb`. Results: `BENCHMARK_RESULTS.md`. Pass 2 adapter weights and summary: `artifacts/pass2_qwen15b_gsm8k/`.
