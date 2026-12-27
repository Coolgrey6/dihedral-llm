# Dihedral-E8 LLM Benchmark Results

## 1. TinyStories 4-Model Matched Comparison (4,000 Steps)

All four models were trained on TinyStories (`seq_len=512`, `batch=8x4`, 8,192 BPE vocab, `lr=3e-4 -> 3e-5` cosine, 4,000 steps) on Kaggle GPU T4 x2 after fixing the double-label-shift bug in `src/dihedral_llm/data/datasets.py`.

| Model | Config | Params | Geometry | Train Time (T4) | Final `val_loss` | Perplexity | Δ vs 22M Baseline |
|---|---|---:|:---:|---:|---:|---:|---:|
| **Baseline** | `configs/tiny_baseline.yaml` | 22,026,624 | Off | ~30 min | 1.5878 | 4.89 | — |
| **Model A** | `configs/tiny_geometry.yaml` | 23,344,664 | Founding E₈ stack | ~83 min | 1.5872 | 4.89 | −0.0006 |
| **Param-Matched Baseline** | `configs/tiny_param_matched_baseline.yaml` | 29,436,288 | Off (`d_ff=2340`) | ~38 min | 1.5395 | 4.66 | −0.0483 |
| **Model B** | `configs/tiny_model_b.yaml` | 29,436,544 | Founding + Later-Ladder | ~118 min | 1.5382 | 4.66 | −0.0496 |

### Key Findings
1. **Double-shift bug fix (prior to this table):** Earlier runs had a double shift (`PackedTokenStream` shifted labels once and `DihedralForCausalLM.forward()` shifted a second time), causing models to predict two tokens ahead (`val_loss ~2.37–2.53`, ppl `10.7–12.5`). Fixing `PackedTokenStream` to return `labels = x.clone()` dropped validation loss to `1.54–1.59` (ppl `4.66–4.89`) and restored coherent TinyStories generation.
2. **Model A vs 22M Baseline:** Effectively tied (`1.5872` vs `1.5878`, `−0.0006` nats) at ~2.8× training time.
3. **Model B vs Param-Matched Baseline (29.4M):** Effectively tied (`1.5382` vs `1.5395`, `−0.0013` nats, within single-seed noise). Roughly **97.5%** of Model B's `−0.0496` improvement over the 22M baseline was explained by its +7.4M extra parameters, at ~3.1× the wall-clock cost of the param-matched baseline. (Which Model B modules hold those parameters was not broken down.)

## 2. Lightweight Param-Matched Geometry Config

To test the low-overhead geometry pieces without the 7.4M-param message-passing tax, `configs/tiny_light_geom.yaml` isolates:
- `ClockRoPE` (multi-scale layer-dependent rotary frequencies)
- `LadderAttentionBias` (`chi` + 16-crossing attention bias)
- `WindowCycle` + `ClockGate`

With `d_ff=1525`, `configs/tiny_light_geom.yaml` has **22,023,792 parameters** (2,832 *fewer* than `configs/tiny_baseline.yaml`).

## 3. Structured & Length-Extrapolation Benchmark (`scripts/bench_geometry.py`)

Evaluates parameter-matched `baseline`, `clock_rope`, and `light_geom` (~1.05M params, 4 layers, `d_model=128`, 400 steps, batch 64, seed 42, Apple MPS):

| Task | Model | Params | Time | In-Dist (1×) | Extrap (2×) | Extrap (3×) |
|---|---|---:|---:|---:|---:|---:|
| **Modular Running Sum (mod 8)** (`L=24→48→72`) | `baseline` | 1,051,776 | 28.6s | 100.0% | 12.6% | 12.8% |
| | `clock_rope` | 1,051,776 | 25.7s | 100.0% | 13.2% | 12.5% |
| | `light_geom` | 1,043,664 | 53.0s | 100.0% | 12.8% | 12.5% |
| **Associative Recall (KV)** (`12→24→36` pairs) | `baseline` | 1,058,944 | 17.6s | 18.8% | 17.4% | 17.0% |
| | `clock_rope` | 1,058,944 | 17.1s | 18.0% | 16.8% | 16.2% |
| | `light_geom` | 1,050,832 | 31.1s | 21.1% | 16.2% | 16.0% |
| **Sequence Copy** (`L=16→32→48`) | `baseline` | 1,052,800 | 20.2s | 100.0% | 6.0% | 6.5% |
| | `clock_rope` | 1,052,800 | 19.6s | 100.0% | 7.3% | 8.7% |
| | `light_geom` | 1,044,688 | 36.6s | 100.0% | 7.4% | 8.4% |

### Takeaways from Section 3
- **Speed:** `clock_rope` has **zero** parameter overhead and runs slightly faster than `baseline` (still uses FlashAttention / SDPA), whereas `light_geom` is ~1.8× slower due to explicit geometric attention bias materialization.
- **In-distribution:** All three solve Modular Running Sum (100%) and Sequence Copy (100%) easily at 400 steps; Associative Recall (48 keys / 16 values, 1 target token per sequence) needs more steps to grok (~18–21%, vs 6.25% chance).
- **Length extrapolation:** All three collapse near chance at 2× and 3× lengths (12.5% chance on mod-8, 6.25% chance on 16-symbol copy), with only a tiny ~1–2% uptick for `clock_rope`/`light_geom` on Sequence Copy. Standard RoPE frequency scaling per layer alone is not enough for zero-shot length generalization without length-varying training or relative-distance bias.

## 4. Planted-Structure Benchmark (`scripts/bench_planted.py`, 3 Seeds)

Parameter-matched `baseline`, `clock_rope`, and `full_geom` (full Model B stack, ~1.33M params each, 300 steps, batch 64, 3 seeds, Apple MPS):

### Option 1: Planted E₈ Root-Graph Random Walk (240 nodes, 56-regular, floor = ln(56) = 4.0254)
| Model | Params | `val_loss` (3-seed mean ± sd) | Excess over floor (KL) |
|---|---:|---:|---:|
| `baseline` | 1,332,352 | `4.2942 ± 0.0031` | +0.2688 nats |
| `clock_rope` | 1,332,352 | `4.2989 ± 0.0032` | +0.2735 nats |
| **`full_geom`** | **1,332,440** | **`4.2049 ± 0.0050`** | **+0.1795 nats (−33.2% KL)** |

**Result:** On data that actually lives on the E₈ root graph, `full_geom` beats the exact parameter-matched baseline by **−0.0893 nats** (>17σ across 3 seeds), cutting excess KL divergence above the theoretical floor by **33.2%**.

### Option 2: Period-14 Extrapolation (train L=64, eval L=64, 128, 256)
| Model | Params | L=64 (1×) | L=128 (2×) | L=256 (4×) |
|---|---:|---:|---:|---:|
| `baseline` | 1,303,680 | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% |
| `clock_rope` | 1,303,680 | 100.0% ± 0.0% | 100.0% ± 0.0% | 98.8% ± 0.9% |
| `full_geom` | 1,303,768 | 100.0% ± 0.0% | 100.0% ± 0.0% | 99.2% ± 0.8% |

**Result:** Standard RoPE already solves fixed-offset period-14 extrapolation at 100.0% up to 4× length; `clock_rope` and `full_geom` are slightly lower at 4× (`98.8%` / `99.2%`).

## 5. Pass 2: Pretrained LLM Adapter Benchmark (`Qwen/Qwen2.5-1.5B-Instruct` on GSM8K)

Zero-initialized residual adapters (`rank=16`, **1,383,452 trainable params = 0.0895%** of the 1.545B base model, exact 0-parameter difference between Control and Dihedral-E₈), trained for 400 steps (`grad_accum=4`, `lr=3e-4 → 3e-5`) on GSM8K `train` (Kaggle T4):

| Variant | Trainable Params | Train Time (T4) | GSM8K Val Loss (`n=100`) | GSM8K Exact Acc (`n=40`) |
|---|---:|---:|---:|---:|
| **Untouched Base (`Qwen2.5-1.5B-Instruct`)** | 0 | — | 0.8286 | 22.5% (9/40) |
| **Base + Control Adapter** | 1,383,452 | 6.9 min (415s) | 0.4172 | 35.0% (14/40) |
| **Base + Dihedral-E₈ Adapter** | 1,383,452 | 8.1 min (489s) | 0.4173 | **40.0% (16/40)** |

**Notes:**
- Both adapters cut answer cross-entropy loss in half (`0.8286 → 0.4172`) and boosted exact GSM8K accuracy substantially over the untouched base (`22.5% → 35.0% / 40.0%`) in under 9 minutes, with Dihedral-E₈ adding only ~18% compute overhead over the control.
- **Larger test (`n=200` GSM8K test problems, greedy decoding):** Untouched base `28.0%` (56/200), Control adapter `46.5%` (93/200), Dihedral-E₈ adapter `47.5%` (95/200).
- Both adapters improve exact accuracy by about 18–19 points over the untouched base. The Dihedral-E₈ adapter is 2 problems ahead of the control, which is well inside the sampling noise at n=200 (standard error ≈ 3.5 points). **We cannot claim the E₈ adapter beats the parameter-matched control on GSM8K.**
- The earlier `n=40` lead (`40.0%` vs `35.0%`) did not hold up on the larger sample and should not be cited as a result.
- **Completed 30-prompt live Arena drift check (`arena_results.csv`, single-model HF Space `36f0df67`, greedy decoding):**
  - Math (`n=20`): Base `15/20` (75.0%) · Control `18/20` (90.0%) · E₈ `18/20` (90.0%)
  - General (`n=9`): Base `8/9` (88.9%) · Control `8/9` (88.9%) · E₈ `8/9` (88.9%)
  - Overall (`n=29`): Base `23/29` (79.3%) · Control `26/29` (89.7%) · E₈ `26/29` (89.7%). Unscored `g10` (photosynthesis) was coherent across all three; Control and E₈ outputs were identical on `18/30` prompts. This small set is a sanity/drift check, not a replacement for the `n=200` GSM8K benchmark.

## 6. Pass 3: Fast $O(8)$ E₈ Lattice Quantization (Zero-Shot, Calibration-Free)

Implements exact branchless Conway–Sloane $O(8)$ nearest-lattice-point decoding on $E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$ with strict finite-rate E₈ theta-series ball caps ($\|\mathbf{q}\|^2 \le 2K(b)$ so codebook size $\le 2^{8b}$), paired with a Randomized Walsh-Hadamard Transform (`RHT`). All controls share identical group sizes, bit budgets, rotation, scale refinement (for weights), and KIVI layout + sink preservation (for KV-cache):
- `scalar`: Gaussian-optimal mid-riser symmetric uniform INT quantization
- `rot_scalar`: **same** `RHT` + Gaussian-optimal scalar quantization (isolates pure E₈ lattice gain from rotation)
- `e8`: **same** `RHT` + exact $O(8)$ spherical-ball E₈ lattice quantization

> **Scope note:** All LLM results below are **simulated (fake) quantization** with zero training and zero calibration data. End-to-end VRAM/latency savings would require fused pack/unpack GPU kernels.

### 6.1 Synthetic & Heavy-Tailed Outlier Verification (`group_size=64`)
| Distribution | Bits | `scalar` | `rot_scalar` | **E₈ (RHT + ball)** | Δ vs `rot_scalar` | Δ vs `scalar` |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian $\mathcal{N}(0, 1)$ | 2 | 9.34 dB | 9.39 dB | **10.24 dB** | **+0.85 dB** | +0.90 dB |
| Gaussian $\mathcal{N}(0, 1)$ | 3 | 14.41 dB | 14.45 dB | **15.93 dB** | **+1.48 dB** | +1.52 dB |
| Gaussian $\mathcal{N}(0, 1)$ | 4 | 19.60 dB | 19.63 dB | **21.45 dB** | **+1.83 dB** | +1.85 dB |
| Student-$t_3$ (outliers) | 2 | 5.27 dB | 9.67 dB | **10.45 dB** | **+0.78 dB** | +5.18 dB |
| Student-$t_3$ (outliers) | 3 | 7.82 dB | 14.79 dB | **16.12 dB** | **+1.33 dB** | +8.31 dB |
| Student-$t_3$ (outliers) | 4 | 9.77 dB | 19.89 dB | **21.60 dB** | **+1.70 dB** | +11.82 dB |

### 6.2 `Qwen/Qwen2.5-1.5B-Instruct` Zero-Shot Linear Weights (`196` layers, `1,310,195,712` params, `G=64`, `refine_scale=True`)
Shared 6-point per-group MSE scale refinement (`SCALE_REFINE_MULTS = (0.75, 0.90, 1.0, 1.20, 1.50, 2.00)`), zero extra metadata bytes. GSM8K evaluated greedily on the first `n=200` test problems (skipped if PPL > 100).

| Bits | Method | WikiText-2 PPL (↓) | Excess PPL vs FP16 | GSM8K `n=200` (↑) |
|---:|---|---:|---:|---:|
| 16 | `fp16` | **11.663** | — | **44.5%** (89/200) |
| 4 | `scalar` (refined) | 15.029 | +3.366 | 28.5% (57/200) |
| 4 | `rot_scalar` (RHT + refined) | 13.013 | +1.350 | 40.0% (80/200) |
| 4 | **E₈ (RHT + refined)** | **12.700** | **+1.037 (−23.2% vs `rot_scalar`)** | **40.0%** (80/200) |
| 3 | `scalar` (refined) | 68.721 | +57.058 | 0.5% (1/200) |
| 3 | `rot_scalar` (RHT + refined) | 18.707 | +7.044 | 27.0% (54/200) |
| 3 | **E₈ (RHT + refined)** | **16.151** | **+4.488 (−36.3% vs `rot_scalar`)** | **29.5%** (59/200) |
| 2 | `scalar` (refined) | 99,671.4 | +99,659.7 | skipped (PPL > 100) |
| 2 | `rot_scalar` (refined) | 604.5 | +592.8 | skipped (PPL > 100) |
| 2 | **E₈ (RHT + refined)** | **215.8** | **+204.1 (2.8× lower PPL)** | skipped (PPL > 100) |

*Key finding:* E₈ cuts excess perplexity loss over `rot_scalar` at every bit width (**−23.2%** at 4-bit, **−36.3%** at 3-bit, **2.8× lower PPL** at 2-bit), and **3-bit E₈ (`29.5%` GSM8K) edges out 4-bit unrotated `scalar` (`28.5%`) using 25% less weight memory.**

### 6.3 `Qwen/Qwen2.5-1.5B-Instruct` KIVI-Layout KV-Cache (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`, `center=True`, `outlier_safe=True`)
Uses the KIVI (ICML 2024) layout to isolate Qwen2.5's fixed per-channel Key outliers (naive per-token K quantization failed across all methods at 5,504–28,717 PPL).

| Bits | Method | WikiText-2 PPL (↓) | Excess PPL vs FP16 | GSM8K `n=200` (↑) |
|---:|---|---:|---:|---:|
| 16 | `fp16` | **8.740** | — | **44.5%** (89/200) |
| 4 | `scalar` (KIVI) | 9.154 | +0.414 | 38.5% (77/200) |
| 4 | `rot_scalar` (KIVI + RHT) | 8.872 | +0.132 | **43.0%** (86/200) |
| 4 | **E₈ (KIVI + RHT + $O(8)$)** | **8.831** | **+0.091 (−31.1% vs `rot_scalar`)** | 42.5% (85/200) |
| 3 | `scalar` (KIVI) | 10.247 | +1.507 | 31.0% (62/200) |
| 3 | `rot_scalar` (KIVI + RHT) | 9.351 | +0.611 | 38.5% (77/200) |
| 3 | **E₈ (KIVI + RHT + $O(8)$)** | **9.065** | **+0.325 (−46.8% vs `rot_scalar`)** | **40.0%** (80/200) |
| 2 | `scalar` (KIVI) | 44.995 | +36.255 | 1.0% (2/200) |
| 2 | `rot_scalar` (KIVI + RHT) | 13.090 | +4.350 | 21.5% (43/200) |
| 2 | **E₈ (KIVI + RHT + $O(8)$)** | **10.994** | **+2.254 (−48.2% vs `rot_scalar`)** | **30.5%** (61/200) |

*Key findings:*
- At **2-bit** (8× KV compression), E₈ cuts `rot_scalar`'s excess PPL nearly in half (**−48.2%**) and boosts GSM8K accuracy by **+9.0 points** (`30.5%` vs `21.5%`, vs `1.0%` unrotated KIVI `scalar`).
- At **3-bit**, E₈ (`9.065` PPL, `40.0%` GSM8K) **beats 4-bit KIVI `scalar` (`9.154` PPL, `38.5%` GSM8K)** on both metrics with 25% less KV memory.

### 6.4 `Qwen/Qwen2.5-3B-Instruct` Zero-Shot Linear Weights (`252` layers, `2,774,745,088` params, `G=64`, `refine_scale=True`)
Shared 6-point per-group MSE scale refinement, zero calibration data, zero training. GSM8K evaluated greedily on the first `n=200` test problems (skipped if PPL > 100).

| Bits | Method | WikiText-2 PPL (↓) | Excess PPL vs FP16 | GSM8K `n=200` (↑) |
|---:|---|---:|---:|---:|
| 16 | `fp16` | **10.534** | — | **47.0%** (94/200) |
| 4 | `scalar` (refined) | 13.909 | +3.375 | 39.0% (78/200) |
| 4 | `rot_scalar` (RHT + refined) | 12.317 | +1.783 | 41.5% (83/200) |
| 4 | **E₈ (RHT + refined)** | **11.298** | **+0.764 (−57.2% vs `rot_scalar`)** | **46.5%** (93/200) |
| 3 | `scalar` (refined) | 119,691.0 | collapsed | skipped (PPL > 100) |
| 3 | `rot_scalar` (RHT + refined) | 113.659 | collapsed | skipped (PPL > 100) |
| 3 | **E₈ (RHT + refined)** | **18.754** | **+8.220 (6.1× lower PPL vs `rot_scalar`)** | **41.0%** (82/200) |
| 2 | `scalar` (refined) | 149,357,748 | collapsed | skipped (PPL > 100) |
| 2 | `rot_scalar` (RHT + refined) | 149,768.8 | collapsed | skipped (PPL > 100) |
| 2 | `e8` (RHT + refined) | 306,100.9 | collapsed | skipped (PPL > 100) |

*Key finding:* E₈'s margin over `rot_scalar` **grows with scale** from `1.5B` to `3B`. At 4-bit on `3B`, E₈ reaches **`46.5%` GSM8K** (within 0.5 pts of FP16 `47.0%`, **+5.0 pts** above `rot_scalar`). At 3-bit, E₈ is the **only** zero-shot RTN method that stays coherent — scoring **`41.0%` GSM8K**, which **beats 4-bit `scalar` (`39.0%`) and virtually ties 4-bit `rot_scalar` (`41.5%`) using 25% less weight memory.**

### 6.5 `Qwen/Qwen2.5-3B-Instruct` KIVI-Layout KV-Cache WikiText-2 PPL (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`, `center=True`, `outlier_safe=True`)

| Bits | `scalar` (KIVI) | `rot_scalar` (KIVI + RHT) | **E₈ (KIVI + RHT + $O(8)$)** | Excess PPL Reduction vs `rot_scalar` |
|---:|---:|---:|---:|---:|
| 16 (`fp16`) | — | — | **7.642** | reference |
| 4 | 7.913 (+0.271) | 7.735 (+0.094) | **7.702 (+0.060)** | **−35.4%** |
| 3 | 8.685 (+1.043) | 8.076 (+0.435) | **7.862 (+0.220)** | **−49.4%** (beats 4-bit `scalar` `7.913`) |
| 2 | 28.449 (+20.807) | 11.445 (+3.803) | **9.355 (+1.713)** | **−55.0%** (−91.8% vs `scalar`) |

*Scaling note:* Across **every single bit width (2, 3, and 4 bits)**, E₈'s KV-cache advantage over `rot_scalar` widens from `1.5B` to `3B`: 2-bit `−48.2% → −55.0%`, 3-bit `−46.8% → −49.4%`, 4-bit `−31.1% → −35.4%`.

### 6.6 Real Hardware-Measured Packed `E8P` Triton Kernel (NVIDIA Tesla T4: VRAM, Throughput & NVML GPU Energy)

To turn simulated bit budgets into real GPU memory and power savings, we built a **2 KiB L1-resident `E8P` + Residual-E₈ codec** (`src/dihedral_llm/quant/e8p_codec.py`) with a fused Triton CUDA decode-GEMV kernel (`src/dihedral_llm/quant/e8p_triton.py`) and non-unrolled loop structure to eliminate register spills. Replacing our earlier online Conway–Sloane Voronoi kernel (`e8_triton.py`, ALU-bound at `2.184 ms` on `11008×4096`) with L1-resident `E8P` lookup accelerated single-layer decode by **6.3×** (`2.184 ms → 0.347 ms`, matching cuBLAS FP16).

#### `meta-llama/Llama-3.1-8B-Instruct` End-to-End (Kaggle 2× Tesla T4, `codec=e8p`, `G=64`, commit `540c781`, 128 tokens × 2 runs)

Total GPU power is sampled directly via NVML (`GPUPowerSampler`) summing Watts across all active GPUs during generation.

| Format | GPUs | VRAM Alloc (MB) | Peak VRAM (MB) | tok/s | Total Power (W) | J/token | Wh/1K tok | Δ Energy vs FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | **2** *(OOMs on 1× 15GB T4)* | 15,324.8 | 15,368.1 | 14.6 | 122.6 | 8.374 | 2.326 | ref |
| **`e8_3b`** (`E8P + E8_240`) | **1** *(2× fewer GPUs)* | **4,782.7** *(3.20× less)* | **4,902.1** | 9.2 | **66.9** *(−45.4%)* | **7.303** | **2.029** | **−12.8%** |
| **`e8_4b`** (`E8P + E8P`) | **1** *(2× fewer GPUs)* | **5,589.2** *(2.74× less)* | **5,705.2** | 8.7 | **66.7** *(−45.6%)* | **7.693** | **2.137** | **−8.1%** |

- **Packing time:** 224 linear layers packed in `164.7s` (`e8_3b`) and `284.6s` (`e8_4b`).
- **Coherent generation samples:**
  - `e8_3b`: *"Optimal sphere packing in 8 dimensions is a mathematical concept that refers to the most efficient way to pack spheres in a space with 8 d..."*
  - `e8_4b`: *"In 8 dimensions, the optimal sphere packing problem is solved by the E8 lattice. The E8 lattice is a lattice in 8-dimensional space t..."*

#### Single-Layer Decode Latency (`M=1`, CUDA Triton `e8p` vs cuBLAS `fp16`)

- **`meta-llama/Llama-3.1-8B-Instruct` run (commit `540c781`):**
  - `256×1536`: `fp16` `0.75 MB` (`1.00×`), `0.028 ms`, `28.0 GB/s` | `e8_3b` `0.15 MB` (`4.92×`), `0.314 ms` (`0.09×`) | `e8_4b` `0.20 MB` (`3.76×`), `0.236 ms` (`0.12×`)
  - `4096×4096`: `fp16` `32.00 MB` (`1.00×`), `0.141 ms`, `238.6 GB/s` | `e8_3b` `6.50 MB` (`4.92×`), `0.260 ms` (`0.54×`) | `e8_4b` `8.50 MB` (`3.76×`), `0.269 ms` (`0.52×`)
  - `11008×4096`: `fp16` `86.00 MB` (`1.00×`), `0.347 ms`, `259.9 GB/s` | `e8_3b` `17.47 MB` (`4.92×`), `0.468 ms` (`0.74×`) | `e8_4b` `22.84 MB` (`3.76×`), `0.536 ms` (`0.65×`)
  - `14336×4096` (Llama-3.1-8B MLP): `fp16` `112.00 MB` (`1.00×`), `0.451 ms`, `260.6 GB/s` | **`e8_3b` `22.75 MB` (`4.92×`), `0.493 ms` (`0.91×` FP16)** | `e8_4b` `29.75 MB` (`3.76×`), `0.564 ms` (`0.80×` FP16)
- **`Qwen/Qwen2.5-1.5B-Instruct` run (`11008×4096`, commit `6e132e1`):** `e8_2b` **`0.347 ms` (`1.00×` cuBLAS FP16 at `7.11×` smaller, 6.3× faster than Voronoi v2 `2.184 ms`)** | `e8_3b` `0.371 ms` (`0.94×` FP16 at `4.92×` smaller) | `e8_4b` `0.418 ms` (`0.83×` FP16 at `3.76×` smaller).

#### `Qwen/Qwen2.5-1.5B-Instruct` End-to-End (Kaggle 1× Tesla T4, `codec=e8p`, `G=64`, commit `6e132e1`, 128 tokens × 3 runs)

| Format | GPUs | VRAM Alloc (MB) | Peak VRAM (MB) | tok/s | Total Power (W) | J/token | Wh/1K tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | 1 | 2,953.5 | 2,963.5 | 26.5 | 65.2 | 2.464 | 0.684 |
| `e8_2b` | 1 | **813.8** *(3.63× less)* | 844.4 | 12.6 | **43.8** *(−32.8%)* | 3.467 | 0.963 |
| `e8_3b` | 1 | **982.8** *(3.01× less)* | 1,010.3 | 12.6 | **47.3** *(−27.5%)* | 3.766 | 1.046 |
| `e8_4b` | 1 | **1,164.1** *(2.54× less)* | 1,191.7 | 12.5 | **48.4** *(−25.8%)* | 3.861 | 1.073 |

*Honest engineering note:* On small `1.5B` models that already fit on 1× T4 in FP16, Python dispatch and per-layer Triton kernel launch overhead cap single-stream decode throughput (`12.6 vs 26.5 tok/s`), making end-to-end `J/token` higher despite ~26–33% lower live GPU wattage. Once a model crosses single-GPU VRAM capacity (`Llama-3.1-8B`: 15.3 GB FP16 on 2× T4 → 4.78 GB 3-bit E8P on 1× T4), GPU consolidation delivers an immediate **−12.8% real measured `J/token`** (and **−8.1%** at 4-bit) even before CUDA-graph capture or C++ fusion.

### 6.7 `meta-llama/Llama-3.1-8B-Instruct` Zero-Shot WikiText-2 PPL (Weights & KIVI KV-Cache)

Cross-architecture generalization test on Meta's `Llama-3.1-8B-Instruct` (`qkv_bias=False`, 2× NVIDIA Tesla T4 `device_map=auto`, 32 chunks × 512 tokens, zero calibration data, zero training).

#### Linear Weights (`G=64`, `refine_scale=True`)

| Bits | Method | WikiText-2 PPL (↓) | Excess PPL vs FP16 | Excess PPL Cut vs `rot_scalar` |
|---:|---|---:|---:|---:|
| 16 | `fp16` | **9.072** | — | reference |
| 4 | `scalar` (refined) | 26.177 | +17.105 | — |
| 4 | `rot_scalar` (RHT + refined) | 9.782 | +0.710 | ref |
| 4 | **E₈ (RHT + refined)** | **9.473** | **+0.401** | **−43.5%** *(−97.7% vs `scalar`)* |
| 3 | `scalar` (refined) | 39,723.077 | collapsed | — |
| 3 | `rot_scalar` (RHT + refined) | 13.568 | +4.496 | ref |
| 3 | **E₈ (RHT + refined)** | **11.416** | **+2.344** | **−47.9%** *(beats 4-bit `scalar` `26.177` by >2.2×)* |
| 2 | `scalar` (refined) | 197,281.685 | collapsed | — |
| 2 | `rot_scalar` (RHT + refined) | 522.603 | collapsed | ref |
| 2 | **E₈ (RHT + refined)** | **179.325** | collapsed (>100) | **2.9× lower PPL** *(needs calibration at 2-bit)* |

#### KIVI-Layout KV-Cache (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`, `center=True`, `outlier_safe=True`)

| Bits | `scalar` (KIVI) | `rot_scalar` (KIVI + RHT) | **E₈ (KIVI + RHT + $O(8)$)** | Excess PPL Reduction vs `rot_scalar` |
|---:|---:|---:|---:|---:|
| 16 (`fp16`) | — | — | **6.937** | reference |
| 4 | 7.047 (+0.110) | **6.984 (+0.047)** | 6.985 (+0.048) | **Tie at lossless floor** *(+0.048 vs +0.047)* |
| 3 | 7.214 (+0.277) | 7.134 (+0.197) | **7.082 (+0.145)** | **−26.4%** *(−47.7% vs `scalar`)* |
| 2 | 8.626 (+1.689) | 8.057 (+1.120) | **7.722 (+0.785)** | **−29.9%** *(−53.5% vs `scalar`)* |

*Cross-architecture note:* Qwen2.5 (`qkv_bias=True`) exhibits extreme fixed per-channel Key outliers; Meta `Llama-3.1-8B-Instruct` (`qkv_bias=False`) does not. Even without Qwen's outlier signature, E₈ slashes excess weight PPL by **−47.9%** at 3-bit and **−43.5%** at 4-bit, and cuts sub-4-bit KV-cache excess PPL by **−29.9%** at 2-bit (`7.722` vs `6.937` FP16) and **−26.4%** at 3-bit. At 4-bit KV-cache on Llama-3.1-8B, `rot_scalar` and E₈ tie at the lossless floor (`6.984` vs `6.985`).

### 6.8 Block-8 Hessian-Calibrated `GPTQ + E8P` (`meta-llama/Llama-3.1-8B-Instruct`, 3-Bit)

Using exact Block-8 Cholesky error feedback in the RHT-rotated domain (`src/dihedral_llm/quant/e8p_gptq.py`, `scripts/bench_e8p_gptq.py`), we calibrated `Llama-3.1-8B-Instruct` strictly on `64 × 512` `wikitext-2-raw-v1` **train** chunks (`damp=0.01`, `refine_scale=True`, `G=64`) and evaluated on the held-out `32 × 512` **test** chunks. All `224` packed linear layers (`6,979,321,856` params, `13,312.0 MB → 2,704.0 MB` = **`4.923×`**, `3.25` eff. bpp, `1,619.6s` on 1× T4) execute on the **exact same 2 KiB L1-resident Triton CUDA kernel** with zero extra runtime overhead.

- **Hessian quantization error reduction:** **`−69.11%`** overall across all 224 layers (layer 1: `−83.4%`, layer 2: **`−88.8%`**, layer 32: `−77.7%`).

| Method (`Llama-3.1-8B-Instruct`, `G=64`) | Bits | WikiText-2 Test PPL (↓) | Excess PPL vs FP16 | Cut vs 3b `rot_scalar` | 1× T4 VRAM |
|---|---:|---:|---:|---:|---:|
| `fp16` baseline (`2× T4`) | 16 | **9.072** | — | — | `15,324.8 MB` *(2× T4)* |
| `scalar` (RTN) | 3 | 39,723.077 | collapsed | — | — |
| `rot_scalar` (RHT, RTN) | 3 | 13.568 | +4.496 | ref | — |
| `e8` (RHT + $O(8)$, RTN) | 3 | 11.416 | +2.344 | −47.9% | `4,782.7 MB` |
| `rot_scalar` (RHT, RTN, for scale) | 4 | 9.782 | +0.710 | — | — |
| **`Block-8 GPTQ + E8P` (64 calib)** | **3** | **9.890** | **+0.818** | **−81.8%** *(−65.1% vs E₈ RTN)* | **`4,763.2 MB`** |

#### Diagnostic Chat Prompts (1× Tesla T4, NVML Power)

| Prompt | Tokens | tok/s | Power (W) | J/token | Status |
|---|---:|---:|---:|---:|---|
| `sphere_packing` | 160 | 9.1 | 66.9 W | **7.314** | Fluent — **RTN refusal eliminated** |
| `general_history` | 160 | 9.1 | 66.7 W | **7.340** | Fluent — **RTN refusal eliminated** (cites Korkine & Zolotarev 1877) |
| `math_word_problem` | 149 | 9.1 | 66.8 W | **7.350** | Fluent step-by-step arithmetic |
| `sqrt_pi` | 122 | 9.0 | 66.6 W | **7.409** | *Honest limit:* still starts slightly wobbly on `√π` vs 4-bit E8P's exact 11 digits |

---

## 7. Pass 4 & Pass 5: Fused QKV+MLP `E8P`, Real Bit-Packed `PackedE8KVCache`, Fused KV Attention & Unified Sub-2b/2b Block-8 GPTQ

### 7.1 Pass 5 Pillar 1: Fused QKV+MLP vs Unfused vs FP16 (`meta-llama/Llama-3.1-8B-Instruct`, NVIDIA Tesla T4 NVML, commit `7b43f1c`)

Zero-copy sibling projection fusion (`src/dihedral_llm/quant/e8_fused.py`, cutting `224 → 128` packed linear modules = **−42.9% fewer Triton launches & RHT transforms per token**) paired with `BLOCK_N=128` cache-line coalescing and dynamic `split_k` (`src/dihedral_llm/quant/e8p_triton.py`, commit `405d59c`), measured via NVML `GPUPowerSampler` (128 tokens × 2 runs):

| Variant | GPUs | Linears | VRAM (MB) | tok/s | Total Power (W) | **J/token** | **Wh/1K tok** | **Δ Energy vs FP16** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | **2** | 225 | 15,316.5 | 14.68 | 119.6 | 8.146 | 2.263 | ref |
| `e8p_3b_unfused` | 1 | 224 | 4,782.2 | 10.78 | 66.7 | 6.185 | 1.718 | −24.1% |
| **`e8p_3b_fused`** | **1** | **128** | **4,788.4** | **12.92** | **66.5** | **5.146** | **1.429** | **−36.8%** |
| `e8p_4b_unfused` | 1 | 224 | 5,585.9 | 10.95 | 66.6 | 6.083 | 1.690 | −25.3% |
| **`e8p_4b_fused`** | **1** | **128** | **5,583.1** | **12.98** | **66.3** | **5.102** | **1.417** | **−37.4%** |

**Single-layer `M=1` T4 kernel latency (commit `405d59c`, `BLOCK_N=128` coalescing + dynamic `split_k`):**
- `4096×14336` (`down_proj`): `fp16` `0.454 ms` | **`e8_3b` `0.368 ms` (`1.23×` faster than FP16)** | **`e8_4b` `0.387 ms` (`1.17×` faster than FP16)** (4.86× faster than earlier `BLOCK_N=32` `1.787 ms`)
- `14336×4096` (`gate`/`up`): `fp16` `0.452 ms` | **`e8_3b` `0.410 ms` (`1.10×` faster than FP16)** | **`e8_4b` `0.421 ms` (`1.07×` faster than FP16)**
- `4096×4096` (`q`/`o_proj`): `fp16` `0.143 ms` | `e8_3b` `0.220 ms` (`0.65×`) | `e8_4b` `0.221 ms` (`0.65×`)
- **Batched `M=8..32` transposed Tensor-Core path (`e8p_dequant_t_triton`, commit `f529610`):** `14336×4096` `M=32` `e8_3b` cut from `5.135 ms → 1.157 ms` (`4.44×` faster, flat across `M=8` `1.147 ms`, `M=16` `1.151 ms`, `M=32` `1.157 ms`).

### 7.2 Pass 5 Pillar 2 & 2b: Real Bit-Packed `PackedE8KVCache` & Fused Zero-Materialization Triton KV Attention (`Llama-3.1-8B-Instruct`, commits `7b43f1c` & `7fa7341`)

Replaces Pass 3's simulated FP16 `QuantizedKVCache` with real GPU-allocated `uint16` (2-bit) / `uint16+uint8` (3-bit) KIVI storage (`src/dihedral_llm/quant/e8_kv_packed.py`) and fused factored-RHT Triton decode attention (`src/dihedral_llm/quant/e8_kv_triton.py`, `31/31` CUDA tests passed, `< 3e-3` FP16 parity vs FP32 SDPA):

| KV Format (`Llama-3.1-8B`, `H_q=32, H_kv=8, D=128`) | Seq Len | FP16 KV MB | Real Packed KV MB | Real Ratio | WikiText-2 PPL (on unrefined 3b wt) | Fused Triton Attn ms (vs FP16 SDPA) |
|---|---:|---:|---:|---:|---:|---:|
| `fp16_kv` (baseline) | 1,024 / 8,192 / 16,384 | 128 / 1,024 / 2,048 | 128 / 1,024 / 2,048 | 1.00× | 15.244 | `0.153` / `0.545` / `1.160 ms` |
| **`e8p_kv_2b` (real `uint16`)** | 1,024 / 8,192 / 16,384 | 128 / 1,024 / 2,048 | **22.8 / 169.8 / 337.9** | **5.60× / 6.03× / 6.06×** | 18.308 | `1.108` / `1.121` / **`1.364 ms` (`0.85×`)** |
| **`e8p_kv_3b` (real `u16+u8`)** | 1,024 / 8,192 / 16,384 | 128 / 1,024 / 2,048 | **30.7 / 233.7 / 465.6** | **4.17× / 4.38× / 4.40×** | **15.850 (+0.606)** | `1.097` / `1.155` / **`1.337 ms` (`0.87×`)** |

*Honest systems note:* `packed_e8p_kv_attention` sits on a `~1.0 ms` eager-Python dispatch floor from `1K → 8K`, then scales only `+0.243 ms` (`2-bit`) / `+0.182 ms` (`3-bit`) from `8K → 16K` vs FP16 SDPA's `+0.615 ms` (**`2.5×–3.4×` flatter bandwidth slope**). CUDA graphs / C++ dispatch are needed to eliminate the `1.0 ms` short-context floor.

### 7.3 Pass 5 Pillar 3: Unified Block-8 GPTQ Head-to-Head (`Qwen/Qwen2.5-3B-Instruct`, Note-17 Gate, commit `7b43f1c`)

All methods share identical `64 × 512` WikiText-2 train calibration, identical Block-8 Cholesky Hessian (`damp=0.01`, `G=64`, seed `42`), and identical `32 × 512` held-out test evaluation:

| Method | Codec | Payload bpp | Total bpp | H-Err Cut vs RTN | **WikiText-2 PPL (↓)** | Excess PPL vs FP16 | Note-17 Verdict vs Matched GPTQ Control |
|---|---|---:|---:|---:|---:|---:|---|
| `fp16` | `fp16` | 16.000 | 16.000 | — | **10.343** | 0.000 | reference |
| **`gptq_e8p_3b`** | `e8p` | 3.000 | 3.250 | **−88.6%** | **11.381** | **+1.038** | **−87.7% excess PPL vs 3b E₈ RTN (`18.754`)** |
| **`gptq_e8p_2b`** | `e8p` | 2.000 | 2.250 | **−92.0%** | **14.720** | **+4.377** | **BEATS `gptq_rot_scalar_2b` (`16.633`) by −30.4% excess PPL** |
| `gptq_rot_scalar_2b` | `rot_scalar` | 2.000 | 2.250 | *(full GPTQ ctrl)* | 16.633 | +6.290 | Matched 2.25 bpp Note-17 control |
| **`gptq_e8s_1.75b`** | `e8s` (`D₄⊕D₄`) | 1.750 | **2.000** | **−92.5%** | **17.614** | **+7.271** | **Exact 2.000 total bpp (`8.00×` true cut)** |
| **`gptq_e8s_1.50b`** | `e8s` (`D₄⊕D₄`) | **1.500** | **1.750** | **−94.6%** | **25.679** | **+15.336** | **BEATS `gptq_bitnet_1.585b` (`28.150`) by −13.9% excess PPL with fewer bits** |
| `gptq_bitnet_1.585b` | `rht_bitnet` | 1.585 | 1.835 | *(full GPTQ ctrl)* | 28.150 | +17.807 | Matched 1.58-bit BitNet Note-17 control |

*(Without GPTQ calibration, Pass 4 commit `fd30afe` confirmed all sub-2.5b zero-shot RTN methods collapse on `Qwen2.5-3B`: `e8p_2b` `10,189`, `rht_bitnet_1.585b` `202,559`, `e8s_1.5b` `444,369`, `e8s_1.75b` `975,226`. Block-8 GPTQ rescues every format and reveals clean lattice wins at both 2.00b and 1.50b; `3-bit` and `2-bit GPTQ-E8P` remain the practical serving sweet spots while `1.50-bit E8S` at `25.679` PPL is a research proof point beating BitNet 1.58b at lower bit-rate.)*

---

## 8. Pass 6: `meta-llama/Llama-3.3-70B-Instruct` (`2× → 1× NVIDIA A100-SXM4-80GB`, NVML, commit `d6f51e5`)

Full production receipts (`pass6_llama70b_prod.json`) measuring `meta-llama/Llama-3.3-70B-Instruct` (`70.6B` params, `80` layers, `H=8192`, `FFN=28672`, `GQA=64/8`, `131.42 GB` FP16/BF16) on Runpod Secure Cloud `NVIDIA A100-SXM4-80GB` (`US-MD-1`, CUDA `13.2`, NVML `GPUPowerSampler` across all active GPUs).

### 8.1 Root-Cause Discovery: Exact RMSNorm Gauge-Spike Folding (`900×` 4-Bit RTN Rescue)

Initial FP16/unfolded calibration degraded 70B quality (`4-bit PPL = 5.228` with Chinese drift; `3-bit PPL = 7.273`; unfolded `4-bit RTN PPL = 7,281.43`). Layer-by-layer inspection revealed extreme RMSNorm × Linear gauge spikes in Meta's checkpoint:
- **Layer 0:** `input_layernorm.weight[6996] = 6.94×10⁻⁶` paired with `v_proj[:, 6996] = 92.0` (exact product `0.00064`), and `post_attention_layernorm.weight[7649] = −2.56×10⁻⁵` paired with `gate_proj[:, 7649] = 92.0`.
- **Layer 33 (`layer 34/80`):** `post_attention_layernorm.weight = 6.6×10⁻⁴` paired with `gate_proj = 125.50` (exact product `0.101`).

Folding all `160` pre-attention and pre-MLP RMSNorms into their downstream linears (`RMSNorm(x; γ) @ Wᵀ = RMSNorm(x; 1) @ (W·γ)ᵀ`, zero runtime overhead, auto-reset via `"rmsnorm_folded": true` in `e8p_manifest.json`) eliminated the spikes completely:

| Stage (`Llama-3.3-70B-Instruct`, `G=64`, `eval = 32×512` WikiText-2) | Dtype | Folded Norms | Calib Tokens | WikiText-2 PPL (↓) | Verbatim English Samples (`fwht`, `lru_cache`, `muffin_math`) |
|---|---|---:|---:|---:|---|
| `fp16` reference (`2× A100`) | `fp16` | 0 | — | **4.325** | 3/3 clean |
| `e8p_4b` RTN (unfolded) | `bf16` | 0 | 0 | 7,281.431 | Collapsed (`138.1%` L0 error) |
| **`e8p_4b` RTN (RMSNorm-folded)** | `bf16` | **160** | 0 | **8.093** *(900× lower)* | `8.03%` L0 error (`17.2×` cut) |
| `gptq_e8p_4b_fused` (initial Pass 6, unfolded) | `fp16` | 0 | 32,768 (WT2) | 5.228 | Failed (Chinese drift & `OrderedDict`) |
| **`gptq_e8p_4b_fused` (RMSNorm-folded + BF16)** | **`bf16`** | **160** | **131,072 (mixed C4+WT2+BOS)** | **4.868** | **3/3 clean English, exact code & math** |
| `gptq_e8p_3b_fused` (initial Pass 6, unfolded) | `fp16` | 0 | 32,768 (WT2) | 7.273 | Failed (incoherent code & looping) |
| **`gptq_e8p_3b_fused` (RMSNorm-folded + BF16)** | **`bf16`** | **160** | **131,072 (mixed C4+WT2+BOS)** | **6.752** | **3/3 clean English, exact code & math** |

### 8.2 End-to-End `2× → 1× A100-SXM4-80GB` Throughput, VRAM & NVML Energy (`B = 1, 4, 8`)

All 560 packed linear layers fuse zero-copy into 320 modules (`80` QKV + `80` Gate/Up groups = `−42.86%` launches). `M >= 2` on Ampere+ (`cc >= 8.0`) dispatches to coalesced `e8p_dequant_t_triton` + cuBLAS Tensor Cores (boosting `B=4` by `2.28×` vs earlier batched GEMV):

| Variant | GPUs | Alloc VRAM | Weight Size (Ratio) | WikiText-2 PPL | Batch | tok/s | Avg Power (W) | **J/token** | Wh/1K tok | Δ Energy vs 2× FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` baseline | **2** | 131.42 GB | 127.50 GB (1.00×) | 4.325 | `B=1` | 9.81 | 475.7 W | 48.501 | 13.473 | ref |
| `fp16` baseline | **2** | 131.42 GB | 127.50 GB (1.00×) | 4.325 | `B=4` | 37.88 | 470.4 W | 12.419 | 3.450 | ref |
| `fp16` baseline | **2** | 131.42 GB | 127.50 GB (1.00×) | 4.325 | `B=8` | 73.79 | 474.4 W | 6.429 | 1.786 | ref |
| **`gptq_e8p_4b_fused`** (`4.25` bpp) | **1** | **37.84 GB** | 33.87 GB (**3.765×**) | **4.868** | `B=1` | 5.81 | **241.3 W** *(−49.3%)* | **41.556** | **11.543** | **−14.3%** |
| **`gptq_e8p_4b_fused`** (`4.25` bpp) | **1** | **37.84 GB** | 33.87 GB (**3.765×**) | **4.868** | `B=4` | **17.52** | 376.2 W | 21.474 | 5.965 | *(eager Triton)* |
| **`gptq_e8p_4b_fused`** (`4.25` bpp) | **1** | **37.84 GB** | 33.87 GB (**3.765×**) | **4.868** | `B=8` | **34.63** | 383.7 W | 11.081 | 3.078 | *(eager Triton)* |
| **`gptq_e8p_3b_fused`** (`3.25` bpp) | **1** | **29.89 GB** | 25.90 GB (**4.923×**) | **6.752** | `B=1` | 6.08 | **234.3 W** *(−50.7%)* | **38.570** | **10.714** | **−20.5%** |
| **`gptq_e8p_3b_fused`** (`3.25` bpp) | **1** | **29.89 GB** | 25.90 GB (**4.923×**) | **6.752** | `B=4` | **17.14** | 358.8 W | 20.935 | 5.815 | *(eager Triton)* |
| **`gptq_e8p_3b_fused`** (`3.25` bpp) | **1** | **29.89 GB** | 25.90 GB (**4.923×**) | **6.752** | `B=8` | **33.89** | 368.3 W | 10.867 | 3.019 | *(eager Triton)* |

### 8.3 70B GQA (`H_q=64, H_kv=8, D=128`) Real Bit-Packed KV Attention (`1× A100-SXM4-80GB`)

| Seq Len | `fp16_sdpa` KV MB (per layer) | `e8p_kv_2b` Real MB (Ratio) | `e8p_kv_3b` Real MB (Ratio) | `fp16_sdpa` ms | `e8p_kv_2b` ms | `e8p_kv_3b` ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4.00 MB | 0.71 MB (5.60×) | 0.96 MB (4.17×) | 0.033 | 0.774 | 0.776 |
| 4,096 | 16.00 MB | 2.68 MB (5.97×) | 3.68 MB (4.35×) | 0.100 | 0.776 | 0.777 |
| 8,192 | 32.00 MB | 5.31 MB (6.03×) | 7.30 MB (4.38×) | 0.180 | 0.773 | 0.776 |
| 16,384 | 64.00 MB | 10.56 MB (6.06×) | 14.55 MB (4.40×) | 0.323 | 0.778 | 0.775 |
| 32,768 | 128.00 MB | **21.06 MB (6.08×)** | **29.05 MB (4.41×)** | 0.629 | **1.046** *(0.60×)* | **1.047** *(0.60×)* |

*Note:* Across all `80` layers of `Llama-3.3-70B` at `32K` context, real bit-packed `PackedE8KVCache` slashes KV VRAM from **`10.24 GB → 1.68 GB`** (`2-bit`, `6.08×`) or **`2.32 GB`** (`3-bit`, `4.41×`). Latency stays completely flat at `~0.77 ms` from `1K → 16K` (eager-Python launch floor) and grows slower than FP16 SDPA from `16K → 32K` (`+0.268 ms` vs `+0.307 ms`).

### 8.4 Pre-Packed Bundle Architecture & Offline Speedups

- **Pre-Packed 70B Checkpoint Bundles (Private Commercial Repository):** `e8p_4b_gptq/e8p_layers.safetensors` (`36.36 GB`), `e8p_3b_gptq/e8p_layers.safetensors` (`27.81 GB`), auto-reset `e8p_manifest.json` (`rmsnorm_folded: true`), `LICENSE`, `USE_POLICY.md`, and complete JSON receipts.
- **Offline Packing Speedup:** Bit-exact Triton encoder `encode_e8p_16bit_triton` (`31.6×` faster than PyTorch on A100: `0.16 ms` vs `5.17 ms`, `0.0` max diff) + batched `_preinvert_block8_diag` cut 70B layer packing from `87.4s → 21.5s` (`4.1×`), completing `128 × 1024` 70B calibration in `52.6 min` (4-bit) / `54.0 min` (3-bit) on `1× A100`.

---

## 9. Pass 7: High-Bandwidth `DP4A` CUDA C++ `E8P` Kernel, CUDA-Graph Decode & vLLM Plugin (`Llama-3.3-70B-Instruct`, `1× A100-SXM4-80GB`, commit `0053c17`)

Full receipts (`pass7_llama70b_dp4a_cudagraph.json`) evaluating our custom CUDA C++ `E8P` decode engine (`src/dihedral_llm/quant/csrc/e8p_cuda.cu`, `src/dihedral_llm/quant/e8p_cuda.py`), full-model CUDA-graph static-cache decoder (`src/dihedral_llm/quant/e8_cudagraph.py`), and `vLLM` custom quantization plugin (`src/dihedral_llm/quant/vllm_e8p.py`) on `1× NVIDIA A100-SXM4-80GB` (`US-MD-1`, native `bfloat16`, NVML `GPUPowerSampler`), loading the Pass 6 RMSNorm-folded `Llama-3.3-70B-Instruct` bundles directly.

### 9.1 Kernel Architecture (`e8p_cuda.cu` v3 `DP4A`)

- **Fused warp-shuffle FWHT + `int8` quantization (`rht64_quant_i8_kernel`, ~8 µs):** Applies the 64-point normalized Walsh-Hadamard transform in warp registers (`__shfl_xor_sync`) and symmetrically quantizes each 64-element activation group to `int8` + `fp32` scale.
- **Low-bank-conflict `4 KiB` `uint2` LUT (`s_lut[512]` + `2 KiB` `s_root[256]`):** Packs 8 signed 8-bit E₈ lattice coordinates (`2×` integers) into a single `64-bit` `uint2` word, halving shared-memory bank conflicts vs 128-bit FP16 LUTs.
- **Branchless 5-op SWAR conditional sign-flip + 1-cycle `__dp4a`:** Flips all 4 signed bytes in a `uint32_t` lane via `(m ^ (ones * 0xFF)) + ones` (`ones = (s4 * 0x00204081u) & 0x01010101u`), computes 8th-bit parity via 1-cycle `__popc`, and accumulates 4 multiply-adds per instruction via `__dp4a` across `M = 1..8` (`BLOCK_N=256`, A100-tuned `split_k`). Batches `M > 8` dispatch to coalesced `e8p_dequant_t_cuda` + cuBLAS Tensor Cores.
- **Parity verified (`11/11` CUDA tests passed in `tests/test_e8p_kernel.py`):** Matches reference `E8P` decoding across `fp16`/`bf16`, `bits=2, 3, 4`, `M=1..16`, `PackedE8Linear`, and `DihedralE8PLinearMethod`.

### 9.2 Single-Layer 70B Microbenchmark (`1× A100-SXM4-80GB`, `bf16`, incl. RHT + `int8` Quant + Split-K Reduction)

| Batch | Layer (`N × K`) | Bits | Weight MB | cuBLAS FP16 (ms) | Pass 6 Triton (ms) | **Pass 7 `DP4A` CUDA (ms)** | Effective BW | Speedup vs Triton | Speedup vs FP16 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M=1` | `o_proj` (`8192×8192`) | 4 / 3 | 34.0 / 26.0 | 0.0979 | 0.1705 / 0.1458 | **0.0660 / 0.0586** | 539.8 / 464.9 GB/s | **2.58× / 2.49×** | **1.48× / 1.67×** |
| `M=1` | `qkv_fused` (`10240×8192`) | 4 / 3 | 42.5 / 32.5 | 0.1182 | 0.1989 / 0.1910 | **0.0749 / 0.0749** | 594.8 / 454.8 GB/s | **2.66× / 2.55×** | **1.58× / 1.58×** |
| `M=1` | `gate_up_fused` (`57344×8192`) | 4 / 3 | 238.0 / 182.0 | 0.6117 | 1.0524 / 0.9945 | **0.3078 / 0.3259** | **810.7** / 585.6 GB/s | **3.42× / 3.05×** | **1.99× / 1.88×** |
| `M=1` | `down_proj` (`8192×28672`) | 4 / 3 | 119.0 / 91.0 | 0.3125 | 0.5688 / 0.5312 | **0.1757 / 0.1789** | **710.3** / 533.3 GB/s | **3.24× / 2.97×** | **1.78× / 1.75×** |
| **`M=1`** | **80-Layer Linear Sum** | **4 / 3** | — | **91.22 ms** | **159.25 / 149.00 ms** | **49.95 / 51.06 ms** *(20.0 / 19.6 tok/s ceiling)* | — | **3.19× / 2.92×** | **1.83× / 1.79×** |
| **`M=4`** | **80-Layer Linear Sum** | **4 / 3** | — | **91.85 ms** | **216.25 / 218.76 ms** | **85.21 / 107.74 ms** *(46.9 / 37.1 tok/s ceiling)* | — | **2.54× / 2.03×** | **1.08×** / 0.85× |

*(Pure `DP4A` GEMV kernel bandwidth excluding activation quant & split-K reduction peaked at `959.5 GB/s` on `gate_up_fused`, `25.2 tok/s` raw linear ceiling.)*

### 9.3 End-to-End `Llama-3.3-70B-Instruct` (`1× A100` `DP4A` + CUDA-Graph vs Pass 6 Triton vs `2× A100 FP16`)

Both `e8p_4b_gptq` and `e8p_3b_gptq` reproduced their exact BF16 calibration WikiText-2 perplexities to 4 decimal places (**`4.8676`** and **`6.7521`**) under `DP4A` `int8` activation quantization with `3/3` clean English generation samples (`fwht_numpy`, `lru_cache`, `muffin_math`):

| Variant & Backend | GPUs | Alloc VRAM | WikiText-2 PPL (↓) | Batch | tok/s | Avg Power (W) | **J/token** | Wh/1K tok | **Δ Speed vs 2× FP16** | **Δ Energy vs 2× FP16** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` baseline | **2** | 131.42 GB | **4.325** | `B=1` | 9.81 | 475.7 W | 48.501 | 13.473 | ref | ref |
| `fp16` baseline | **2** | 131.42 GB | **4.325** | `B=4` | 37.88 | 470.4 W | 12.419 | 3.450 | ref | ref |
| `fp16` baseline | **2** | 131.42 GB | **4.325** | `B=8` | **73.79** | 474.4 W | **6.429** | 1.786 | ref | ref |
| **`gptq_e8p_4b` (`DP4A` CUDA-Graph)** | **1** | **37.79 GB** | **4.8676** | **`B=1`** | **15.15** | 352.6 W | **23.275** | **6.465** | **+54.4% FASTER** | **−52.0%** |
| `gptq_e8p_4b` (`DP4A` Eager) | 1 | 37.79 GB | 4.8676 | `B=1` | 13.03 | 313.0 W | 24.021 | 6.672 | +32.8% FASTER | −50.5% |
| **`gptq_e8p_4b` (`DP4A` Eager)** | **1** | **37.79 GB** | **4.8676** | **`B=4`** | **39.34** | 322.5 W | **8.196** | **2.277** | **+3.9% FASTER** | **−34.0%** |
| `gptq_e8p_4b` (`DP4A` CUDA-Graph) | 1 | 37.79 GB | 4.8676 | `B=4` | 32.71 | 329.5 W | 10.073 | 2.798 | −13.6% | −18.9% |
| **`gptq_e8p_4b` (`DP4A` Eager)** | **1** | **37.79 GB** | **4.8676** | **`B=8`** | **39.62** | **263.2 W** | **6.642** | **1.845** | −46.3% | +3.3% *(−40.1% vs Triton)* |
| `gptq_e8p_4b` (`DP4A` CUDA-Graph) | 1 | 37.79 GB | 4.8676 | `B=8` | 32.33 | 282.8 W | 8.749 | 2.430 | −56.2% | +36.1% |
| **`gptq_e8p_3b` (`DP4A` CUDA-Graph)** | **1** | **29.89 GB** | **6.7521** | **`B=1`** | **14.58** | 329.5 W | **22.599** | **6.278** | **+48.6% FASTER** | **−53.4%** |
| `gptq_e8p_3b` (`DP4A` Eager) | 1 | 29.89 GB | 6.7521 | `B=1` | 13.23 | 301.4 W | 22.783 | 6.329 | +34.9% FASTER | −53.0% |
| **`gptq_e8p_3b` (`DP4A` Eager)** | **1** | **29.89 GB** | **6.7521** | **`B=4`** | **32.00** | 278.5 W | **8.702** | **2.417** | −15.5% | **−29.9%** |
| `gptq_e8p_3b` (`DP4A` CUDA-Graph) | 1 | 29.89 GB | 6.7521 | `B=4` | 27.38 | 287.6 W | 10.503 | 2.917 | −27.7% | −15.4% |
| **`gptq_e8p_3b` (`DP4A` Eager)** | **1** | **29.89 GB** | **6.7521** | **`B=8`** | **33.59** | **238.6 W** | **7.102** | **1.973** | −54.5% | +10.5% *(−34.6% vs Triton)* |
| `gptq_e8p_3b` (`DP4A` CUDA-Graph) | 1 | 29.89 GB | 6.7521 | `B=8` | 28.15 | 255.3 W | 9.069 | 2.519 | −61.9% | +41.1% |

### 9.4 Honest Engineering Insights from Pass 7

1. **Why CUDA-Graph wins `B=1` while Eager wins `B=4/8`:** At `B=1`, eager PyTorch dispatch overhead across 80 layers (`~12.6 ms/step`) is eliminated by `CUDAGraphE8Decoder` (`13.03 → 15.15 tok/s`, `+16.3%`). At `B=4/8`, Hugging Face's `StaticCache` (`max_cache_len=1024`) forces SDPA to scan all `1,024` padded KV slots on every decode token, whereas Eager `DynamicCache` attends only to the live `~100–200` tokens — making Eager faster (`39.34` vs `32.71 tok/s` at `B=4`). Replacing HF `StaticCache` with paged attention (`vLLM`) solves both simultaneously.
2. **Why `B=8` plateaus near `B=4`:** `e8p_cuda.py` routes `M <= 8` to the `DP4A` GEMV kernel (which loops serially over `M` rows per tile) and switches to `e8p_dequant_t_cuda` + cuBLAS Tensor Cores at `M > 8`. Lowering that crossover to `M >= 6` is the next clear high-batch speedup.
3. **Zero PPL penalty from `int8` activation quant:** Per-group (`G=64`) symmetric `int8` activation quantization after the 64-point Walsh-Hadamard transform (which Gaussianizes activation outliers) caused **0.0000 WikiText-2 PPL drift** on both 4-bit (`4.8676`) and 3-bit (`6.7521`) 70B models.
