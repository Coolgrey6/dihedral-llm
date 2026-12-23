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
