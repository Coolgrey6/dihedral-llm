# Dihedral-E8

Bit-packed **E₈ lattice quantization** and **fused Triton CUDA decode kernels** (`E8P` / `E8S` / `PackedE8Linear` / `PackedE8KVCache`) for LLM weights and KIVI KV-cache, with **zero-copy QKV+MLP projection fusion**, **Block-8 Hessian-calibrated `GPTQ + E8P/E8S`**, OpenAI-compatible serving (`dihedral_serve.py`), and NVML-measured NVIDIA Tesla T4 hardware receipts.

- **Core quantization stack:** `src/dihedral_llm/quant/e8p_codec.py` (2 KiB L1-resident `E8P` + Residual-E₈), `src/dihedral_llm/quant/e8s_codec.py` (`D₄⊕D₄` 1.50-bit / 1.75-bit `E8S`), `src/dihedral_llm/quant/e8p_triton.py` (`BLOCK_N=128` coalesced decode-GEMV + transposed Tensor-Core batched path), `src/dihedral_llm/quant/e8_fused.py` (zero-copy QKV + Gate/Up fusion), `src/dihedral_llm/quant/e8_kv_packed.py` & `e8_kv_triton.py` (real bit-packed `PackedE8KVCache` + fused zero-materialization KV attention), `src/dihedral_llm/quant/e8p_gptq.py` (unified Block-8 Cholesky `GPTQ + E8P/E8S`), and `src/dihedral_llm/quant/e8_packed.py` (`PackedE8Linear`).
- **Attribution & scope:** Pass 3–5 quantization (`src/dihedral_llm/quant/`) builds on classical E₈ lattice geometry and established quantization methods — Conway–Sloane $O(8)$ decoding (1982), QuIP#-style 2 KiB `E8P` codebooks (Tseng et al., 2024), GPTQ/LDLQ (Frantar et al., 2023), and KIVI KV-cache layout (Liu et al., 2024) — contributing our open-source fused `E8P`/`E8S` Triton CUDA kernels, zero-copy QKV+MLP fusion, real bit-packed `PackedE8KVCache`, unified Block-8 `GPTQ`, and NVML hardware receipts. DihedralCore's original Series A/S priors (Green parity, 14-step clock, 600-cell/folding, and pure-math [Series S10](https://www.dihedralcore.com/series-s10)) live separately in `src/dihedral_llm/geometry/` (Pass 1–2 below).
- **License:** Open-source under `AGPL-3.0-or-later` ([`LICENSE`](LICENSE), [`docs/LICENSING.md`](docs/LICENSING.md)). Commercial non-AGPL licenses are available for proprietary products and hosted services.

**Links:** [Interactive Hub & Receipts](https://www.dihedralcore.com/llm/) · [Live Llama-3.1-8B ZeroGPU Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-llama-arena) · [Qwen2.5-1.5B Adapter Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-arena) · [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) · [`paper/dihedral_e8_paper.md`](paper/dihedral_e8_paper.md) · [Kaggle Notebook](notebooks/kaggle_e8_quant_bench.ipynb) · [`docs/LICENSING.md`](docs/LICENSING.md) · [Fund GPU Benchmarks (Donate)](https://donate.stripe.com/4gM14ofxP8xVf2a8pU1kA00)

---

## Measured Hardware Receipts (NVIDIA Tesla T4, NVML — Pass 5)

`meta-llama/Llama-3.1-8B-Instruct` end-to-end generation (`codec=e8p`, `G=64`, commit `7b43f1c`, 128 tokens × 2 runs, total GPU power sampled via NVML `GPUPowerSampler` across all active GPUs) with Pass 5 `BLOCK_N=128` cache-line coalescing, dynamic `split_k`, and zero-copy QKV + Gate/Up projection fusion (`224 → 128` packed linears, **`−42.9%` fewer kernel launches & RHT transforms per token**):

| Format | GPUs | Linears | VRAM Alloc (MB) | tok/s | Total Power (W) | **J/token** | **Wh/1K tok** | **Δ Energy vs FP16** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | **2** *(OOMs on 1× 15 GB T4)* | 225 | 15,316.5 | 14.68 | 119.6 | 8.146 | 2.263 | ref |
| `e8p_3b_unfused` (Pass 5 kernel) | 1 | 224 | 4,782.2 | 10.78 | 66.7 | 6.185 | 1.718 | −24.1% |
| **`e8p_3b_fused` (QKV+MLP Fused)** | **1** *(2× fewer GPUs)* | **128** | **4,788.4** *(3.20× less)* | **12.92** | **66.5** *(−44.4%)* | **5.146** | **1.429** | **−36.8%** |
| `e8p_4b_unfused` (Pass 5 kernel) | 1 | 224 | 5,585.9 | 10.95 | 66.6 | 6.083 | 1.690 | −25.3% |
| **`e8p_4b_fused` (QKV+MLP Fused)** | **1** *(2× fewer GPUs)* | **128** | **5,583.1** *(2.74× less)* | **12.98** | **66.3** *(−44.6%)* | **5.102** | **1.417** | **−37.4%** |

*(Earlier Pass 3 unfused baseline at commit `540c781`: `e8_3b` `9.2 tok/s`, `7.303 J/tok` [`−12.8%`]; `e8_4b` `8.7 tok/s`, `7.693 J/tok` [`−8.1%`]. Pass 5 fusion + `BLOCK_N=128` coalescing boosts single-T4 throughput **`+40.4%` to `+49.2%`** — reaching **`88.4%` of 2× T4 FP16 speed on 1× T4** — and nearly **triples** measured electricity savings to **`−36.8%` / `−37.4%` `J/token`**.)*

**Single-layer decode (`M=1`, CUDA Triton `e8p` vs cuBLAS `fp16`, commit `405d59c`):**
- `4096×14336` (`Llama-3.1-8B down_proj`): `e8_3b` **`0.368 ms` (`1.23×` FASTER than cuBLAS FP16 `0.454 ms`** at `4.92×` smaller); `e8_4b` **`0.387 ms` (`1.17×` FASTER than FP16)** at `3.76×` smaller.
- `14336×4096` (`Llama-3.1-8B gate/up`): `e8_3b` **`0.410 ms` (`1.10×` FASTER than FP16 `0.452 ms`)**; `e8_4b` **`0.421 ms` (`1.07×` FASTER than FP16)**.
- `4096×4096` (`q/o_proj`): `e8_3b` `0.220 ms` (`0.65×` FP16 `0.143 ms`); `e8_4b` `0.221 ms`.
- `11008×4096` (Pass 4 `e8s_1.5b` / `e8_2b`, commit `fd30afe`): `e8_2b` `0.373 ms` (`1.21×` faster on `14336×4096`); `e8s_1.5b` (`9.14×` smaller) `0.400 ms` (`1.13×` faster on `14336×4096`, `1.18×` faster on `11008×4096`).

**Real Bit-Packed `PackedE8KVCache` & Fused Zero-Materialization KV Attention (`Llama-3.1-8B`, commits `7b43f1c` / `7fa7341`):**
- **Real GPU KV VRAM (not simulated):** `1,024.0 MB → 169.8 MB` at 8K context (**`6.03×` cut**; `6.06×` at 16K) in real `uint16` 2-bit `E8P`, and `1,024.0 MB → 233.7 MB` (**`4.38×` cut**; `4.40×` at 16K, adding only `+0.606` PPL on unrefined 3-bit weights) in 3-bit `uint16+uint8`.
- **Fused Triton `packed_e8p_kv_attention` (`e8_kv_triton.py`, `31/31` CUDA tests passed):** Factors inverse RHT outside both `Q·K^T` and `P·V` with zero FP16 K/V materialization (`0.85×–0.87×` of FP16 SDPA latency at 16K: `1.364 / 1.337 ms` vs `1.160 ms`, with a **`2.5×–3.4×` flatter marginal slope** from `8K → 16K` under eager Python dispatch).

**Honest hardware limits:**
- **`Qwen/Qwen2.5-1.5B-Instruct` (commit `6e132e1`, 1× T4, Pass 3 unfused):** Because FP16 already fits on 1× T4 (`2,953.5 MB`), Python dispatch and per-layer launch overhead cap `tok/s` (`12.6 vs 26.5`), raising `J/token` (`3.467–3.861 vs 2.464`) despite `−25.8%` to `−32.8%` lower live Watts (`43.8–48.4 vs 65.2 W`).
- **Eager-Python KV attention floor (`1K–8K`):** `packed_e8p_kv_attention` exhibits a ~`1.0 ms` eager-Python launch floor from `1K → 8K` before its `2.5×–3.4×` lower memory-bandwidth slope catches FP16 SDPA around `16K–32K`; CUDA-graph capture or C++ fusion is needed to beat FP16 SDPA at short (`1K–4K`) contexts.
- **Blackwell `NVFP4`:** Native 4-bit Tensor Cores on NVIDIA B200/GB200 win dense 4-bit compute in silicon. E₈ targets 2–3 bit KV-cache, calibrated 2–3 bit weights, and existing H100/H200/A100/T4/edge fleets lacking native sub-4-bit hardware.

---

## Quantization Accuracy (`GPTQ + E8P`, Zero-Shot Weights, & KIVI KV-Cache)

All comparisons match bit budgets, group size, randomized Walsh-Hadamard rotation (`RHT`), scale refinement (weights), and KIVI layout + sink tokens (KV-cache). Zero-shot weight and KV-cache PPL/GSM8K numbers below are simulated (fake) quantization in PyTorch; Block-8 `GPTQ + E8P` executes directly on the bit-packed `e8p_triton.py` kernel.

### Block-8 Hessian-Calibrated `GPTQ + E8P / E8S` (3-Bit, 2-Bit & Sub-2-Bit)

- **`meta-llama/Llama-3.1-8B-Instruct` (3-bit `GPTQ-E8P`, `64 × 512` WikiText-2 train calib, `damp=0.01`, `G=64`):** **`9.890`** WikiText-2 Test PPL (`FP16 = 9.072`) — **`−81.8%` excess PPL vs 3-bit `rot_scalar` (`13.568`)** and **`−65.1%` vs 3-bit E₈ RTN (`11.416`)** with **`−69.11%`** Hessian error reduction across all 224 layers (`2,704.0 MB`, `4.923×`, `4,763.2 MB` 1× T4 VRAM). Eliminates both earlier 3-bit chat refusals; live HF ZeroGPU Arena now runs both `e8p_3b_gptq` and `e8p_4b_gptq` fused.
- **`Qwen/Qwen2.5-3B-Instruct` Note-17 Head-to-Head (`64` calib / `32` test chunks, identical Cholesky Hessian, commit `7b43f1c`):**
  - `fp16`: `10.343` PPL
  - **`gptq_e8p_3b` (`3.25` total bpp):** **`11.381` PPL** (`−88.6%` H-err; `−87.7%` excess PPL vs 3-bit E₈ RTN `18.754`)
  - **`gptq_e8p_2b` (`2.25` total bpp):** **`14.720` PPL** (`−92.0%` H-err) — **beats matched `gptq_rot_scalar_2b` (`16.633`) by `−30.4%` excess PPL** at identical `2.25` bpp (rescued from `10,189` RTN collapse)
  - **`gptq_e8s_1.75b` (`2.00` exact total bpp incl. scales):** **`17.614` PPL** (`−92.5%` H-err, `8.00×` true cut)
  - **`gptq_e8s_1.50b` (`1.75` total bpp, 256-B LUT):** **`25.679` PPL** (`−94.6%` H-err) — **beats matched `gptq_bitnet_1.585b` (`28.150` PPL at `1.835` bpp) by `−13.9%` excess PPL using fewer bits** *(research proof; 3-bit & 2-bit `GPTQ-E8P` remain the practical serving sweet spots)*.

### Zero-Shot Linear Weights (`G=64`, `refine_scale=True`, Calibration-Free)

- **`Llama-3.1-8B-Instruct` (PPL, `FP16 = 9.072`):** 4-bit E₈ **`9.473`** (`−43.5%` excess PPL vs `rot_scalar` `9.782`, `−97.7%` vs `scalar` `26.177`) · 3-bit E₈ RTN **`11.416`** (`−47.9%` vs `rot_scalar` `13.568`, beats 4-bit `scalar` by >2.2×) · 2-bit E₈ `179.325` (`2.9×` lower than `rot_scalar` `522.603`; uncalibrated RTN still >100).
- **`Qwen2.5-3B-Instruct` (`n=200` GSM8K, `FP16 = 10.534` / `47.0%`):** 4-bit E₈ **`11.298` PPL / `46.5%` GSM8K** (`rot_scalar` `12.317` / `41.5%`, **`−57.2%` excess PPL**) · 3-bit E₈ **`18.754` PPL / `41.0%` GSM8K** (only coherent zero-shot method; `rot_scalar` `113.659`) · 2-bit RTN collapses across all methods (`306,100.9` E₈).
- **`Qwen2.5-1.5B-Instruct` (`n=200` GSM8K, `FP16 = 11.663` / `44.5%`):** 4-bit E₈ **`12.700` PPL / `40.0%` GSM8K** (`rot_scalar` `13.013` / `40.0%`, `−23.2%` excess PPL) · 3-bit E₈ **`16.151` PPL / `29.5%` GSM8K** (`rot_scalar` `18.707` / `27.0%`, `scalar` `68.721` / `0.5%`, `−36.3%` excess PPL) · 2-bit E₈ `215.8` (`2.8×` lower than `rot_scalar` `604.5`, skipped >100 PPL).

### 2-Bit & 3-Bit KIVI KV-Cache (`K` per-channel `G=32`, `V` per-token `G=128`, `sink=4`)

- **`Llama-3.1-8B-Instruct` (PPL, `FP16 = 6.937`):** 2-bit E₈ **`7.722`** vs `8.057` (`rot_scalar`, **`−29.9%` excess PPL**, `−53.5%` vs `scalar` `8.626`) · 3-bit E₈ **`7.082`** vs `7.134` (**`−26.4%`**) · 4-bit tie (`6.985` vs `6.984`).
- **`Qwen2.5-3B-Instruct` (PPL, `FP16 = 7.642`):** 2-bit E₈ **`9.355`** vs `11.445` (`rot_scalar`, **`−55.0%` excess PPL**, `−91.8%` vs `scalar` `28.449`) · 3-bit E₈ **`7.862`** vs `8.076` (**`−49.4%`**, beats 4-bit `scalar` `7.913`) · 4-bit E₈ **`7.702`** (`−35.4%`).
- **`Qwen2.5-1.5B-Instruct` (`n=200` GSM8K, `FP16 = 8.740` / `44.5%`):** 2-bit E₈ **`10.994` PPL / `30.5%` GSM8K** vs `13.090` / `21.5%` (`rot_scalar`, **`−48.2%` excess PPL, `+9.0` pts GSM8K**) and `44.995` / `1.0%` (`scalar`) · 3-bit E₈ **`9.065` PPL / `40.0%` GSM8K** (beats 4-bit `scalar` `9.154` / `38.5%`).

Full tables and methodology notes: [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md).

---

## Quickstart & Reproduction (Quantization & Kernels)

Python 3.9+ and a CUDA GPU are recommended for Triton kernel benchmarks. CPU is sufficient for unit tests and geometry checks.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/Coolgrey6/dihedral-llm.git
```

Pack any Hugging Face causal LM with the 2 KiB L1-resident `E8P` Triton CUDA kernel (frees FP16 weights from VRAM):

```python
from dihedral_llm.quant import pack_model_linear_weights

stats = pack_model_linear_weights(model, bits=3, group_size=64, codec="e8p", fuse_projections=True)
```

Serve any packed model behind an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/health`):

```bash
python3 scripts/dihedral_serve.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3 --fuse --kv-bits 2 --port 8000
```

Verify and reproduce benchmarks:

```bash
# Run test suite (49 local + 31 CUDA Triton tests)
python -m pytest tests/test_e8_quant.py tests/test_e8_packed.py tests/test_e8p_kernel.py tests/test_e8p_gptq.py tests/test_e8s_codec.py tests/test_pass5.py -q

# Pass 5 Pillar 1 & 2: Fused QKV+MLP (NVML Watts & J/tok) + Real PackedE8KVCache + Fused KV Attention
python3 scripts/bench_pass5.py --model meta-llama/Llama-3.1-8B-Instruct --modes fusion kv kv_attn --bits 3 4 --out pass5_llama8b.json

# Pass 5 Pillar 3: Unified Block-8 GPTQ Head-to-Head (3b/2b E8P vs rot_scalar, 1.75b/1.50b E8S vs BitNet 1.58b)
python3 scripts/bench_pass5.py --model Qwen/Qwen2.5-3B-Instruct --modes gptq --n-calib 64 --n-eval 32 --out pass5_qwen3b_gptq.json

# Block-8 Hessian-calibrated GPTQ + E8P (3-bit Llama-3.1-8B: 9.890 PPL, -69.11% H-err)
python scripts/bench_e8p_gptq.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3 --nsamples 64

# Simulated O(8) weight & KIVI KV-cache sweeps (synthetic, weights, kv)
python scripts/bench_e8_quant.py --mode synthetic adapter
python scripts/bench_e8_quant.py --mode weights --model Qwen/Qwen2.5-1.5B-Instruct --bits 2 3 4 --refine-scale --gsm8k-n 200
python scripts/bench_e8_quant.py --mode kv --model Qwen/Qwen2.5-1.5B-Instruct --bits 2 3 4 --kv-layout per_channel --k-group-size 32 --sink-tokens 4 --gsm8k-n 200
```

**Real next milestones:** CUDA-graph capture for short-context `packed_e8p_kv_attention`, batched A100/H100/L40S throughput benchmarks, end-to-end `vLLM`/FlashAttention integration, and 70B-class evaluation.

---

## Support Open-Source GPU Benchmarks

All code, benchmark harnesses, and pre-packed model downloads remain **free and open**. If these Triton CUDA kernels or receipts help your research or lower your GPU spend, you can make a voluntary contribution to fund cloud A100/H100 benchmarks (`Llama-3.3-70B`, `Qwen2.5-Coder-32B`, and CUDA-graph KV-cache fusion):

- **Donate (Choose Any Amount via Stripe):** https://donate.stripe.com/4gM14ofxP8xVf2a8pU1kA00

---

## Commercial Licensing & Quantization Consulting

This open-source repository is licensed under **`AGPL-3.0-or-later`** (see [`LICENSE`](LICENSE) and [`docs/LICENSING.md`](docs/LICENSING.md)). Commercial **non-AGPL licenses** are available for teams deploying the `E8P` kernels, `PackedE8Linear`, or Block-8 `GPTQ + E8P` calibration inside proprietary products, appliances, or hosted services without AGPL source-disclosure obligations.

Two engagement options:

1. **Fixed-Scope Model & KV-Cache Compression Benchmark**
   - Evaluation on your target model and target GPU(s) (weights, KV-cache, or both).
   - **Deliverables:** reproducible benchmark scripts plus accuracy (PPL / task metrics), allocated & peak VRAM, `tok/s`, and NVML energy (`W`, `J/token`) receipts compared against matched scalar and RHT baselines.
2. **Custom Kernel Integration & Commercial License**
   - Non-AGPL commercial license covering the `E8P` kernel stack and calibration tooling.
   - **Deliverables:** engineering integration into `vLLM`, TensorRT-LLM, or custom PyTorch/Triton serving stacks (including batched decode kernels, KV-cache fusion, or Hessian calibration workflows).

**Contact:** `donniebugden75@gmail.com` — include your target model, GPU fleet, and latency/memory constraints.

---

## Earlier Work (Pass 1–2: Controlled Geometry Priors & Adapters)

Prior to Pass 3 quantization, this repository began as a controlled decoder-only language model (`DihedralForCausalLM`) and parameter-matched adapter testbed using optional inductive biases from Donald Bugden’s Dihedral Core notes: the E₈ root lattice, the two icosian shells, Green-parity labels, the 14-step dimensional clock, and lattice-folding weights. The geometry is a prior, not a physical claim; with `use_geometry: false` the same code is a matched vanilla transformer.

### Summary of Pass 1–2 Findings (Including Ties)

- **Planted E₈ root-graph random walks (3 seeds, ~1.33M params):** `full_geom` beat the parameter-matched baseline (`4.2049 ± 0.0050` vs `4.2942 ± 0.0031`, >17σ), cutting excess KL above the `ln(56)` floor by **−33.2%**.
- **TinyStories 4-model matched comparison (honest tie):** At 29.4M params, Model B (`1.5382`) effectively tied the param-matched baseline (`1.5395`, `−0.0013` nats) at ~3.1× training time; 22M Model A (`1.5872`) tied the 22M baseline (`1.5878`).
- **`Qwen2.5-1.5B-Instruct` GSM8K adapters (Pass 2, honest tie):** At exact parameter parity (`1,383,452` trainable params = `0.0895%`), on `n=200` test problems Dihedral-E₈ (`47.5%`, 95/200) and Control (`46.5%`, 93/200) both gained ~18–19 pts over the untouched base (`28.0%`, 56/200), well within sampling noise (SE ≈ 3.5 pts). On the 30-prompt Arena check (`n=29` scored), Control and E₈ tied at `26/29` (`89.7%`) vs Base `23/29` (`79.3%`).

### What Is Implemented (Pass 1–2)

- Frozen census: 240 roots of length √2, Gram spectrum, 56-regular root graph, adjacency eigenvalues 56, 28, 8, −2, −4
- Elser–Sloane projection to shells $\mathcal{I}_0 \cup \varphi\mathcal{I}_0$
- Quaternionic map $q \mapsto q^2 + C(\varphi)$ and median Green labels
- Soft E₈ quantization with a straight-through mix
- Attention bias from root inner products, shell agreement, and Green parity
- Clock residual gates and Theory III folding weights
- Optional parity gate, graph message passing, and residual auxiliary loss
- Hugging Face `PreTrainedModel` wrapper, mixed precision, gradient checkpointing, resume
- TinyStories first; FineWeb-Edu and OpenHermes configs included
- Evaluation: validation loss, samples, distinct-n, repetition, loop score
- SHA-256 run receipts inspired by Dihedral Verify `.car` files

Research notes: [`docs/RESEARCH.md`](docs/RESEARCH.md)
Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
Model B: [`docs/MODEL_B.md`](docs/MODEL_B.md)
Ablations: [`docs/ABLATION.md`](docs/ABLATION.md)
Free compute: [`docs/FREE_COMPUTE.md`](docs/FREE_COMPUTE.md)

### Geometry Check & Smoke Test

```bash
python scripts/verify_geometry.py
python -m pytest tests -q
python scripts/smoke_train.py
```

Expected certificates include 240 roots, 6,720 edges, Green agreement on 224/240 projected roots, and edge correlation $+3/28$.

### Tokenizer

Default configs use an 8k BPE so the tiny models stay near 22–23M parameters:

```bash
python scripts/prepare_data.py --train-tokenizer --vocab-size 8192 --out artifacts/tokenizer_8k
```

If that directory is missing, training falls back to GPT-2 and the parameter count rises. `configs/tiny_gpt2.yaml` is the explicit GPT-2 path.

### Train

```bash
python scripts/count_params.py --config configs/tiny_geometry.yaml

python scripts/train.py --config configs/tiny_baseline.yaml
python scripts/train.py --config configs/tiny_geometry.yaml
python scripts/train.py --config configs/tiny_model_b.yaml
```

Resume after a Colab or Kaggle timeout:

```bash
python scripts/train.py --config configs/tiny_geometry.yaml --resume
```

Short sweeps over learning rate, bias strength, and quantization temperature:

```bash
python scripts/sweep.py --sweep configs/sweep.yaml
```

Larger free datasets:

```bash
python scripts/train.py --config configs/fineweb_edu.yaml
python scripts/train.py --config configs/openhermes.yaml
```

### Evaluate

```bash
python scripts/evaluate.py --checkpoint runs/tiny_geometry/hf --out runs/eval_geometry.json
python scripts/evaluate.py --checkpoint runs/tiny_baseline/hf --out runs/eval_baseline.json
python scripts/compare_runs.py \
  --baseline runs/tiny_baseline/history.json \
  --model-a runs/tiny_geometry/history.json \
  --model-b runs/tiny_model_b/history.json
python scripts/generate.py --checkpoint runs/tiny_geometry/hf --prompt "Once upon a time"
```

Compare only matched runs: same tokenizer, width, depth, steps, and data.

### Quickstart (Drop-In E₈ Adapter)

```python
from transformers import AutoModelForCausalLM
from dihedral_llm.adapters import attach_adapters

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
# Swap kind="e8" vs kind="control" for exact parameter-matched A/B testing
adapters = attach_adapters(model, kind="e8", rank=16, freeze_base=True)
```

### Notebooks

| Notebook | Use |
| --- | --- |
| `notebooks/colab_train.ipynb` | Colab T4, Drive checkpoints, resume |
| `notebooks/kaggle_train.ipynb` | Kaggle P100 / dual T4, weekly quota |
| `notebooks/geometry_explorer.ipynb` | Recompute the census |
| `notebooks/eval_compare.ipynb` | Read history and eval JSON |
| `notebooks/kaggle_e8_quant_bench.ipynb` | Fast $O(8)$ E₈ weight & KIVI KV-cache quantization (`Qwen2.5-1.5B` & `3B`) |

### Website & Gradio Demo

Static pages for a subdirectory or subdomain of [dihedralcore.com](https://www.dihedralcore.com):

```bash
python3 -m http.server 8080 --directory website
```

Open `http://127.0.0.1:8080`. After a checkpoint exists, the generation demo is:

```bash
pip install gradio
python scripts/demo_gradio.py --checkpoint runs/tiny_geometry/hf
```

### Hugging Face

`DihedralForCausalLM` subclasses `PreTrainedModel`. A finished run writes `runs/<name>/hf`, which can be uploaded to the Hub and later wrapped in a Space.

```python
from dihedral_llm import DihedralForCausalLM
from transformers import AutoTokenizer

model = DihedralForCausalLM.from_pretrained("runs/tiny_geometry/hf")
tok = AutoTokenizer.from_pretrained("runs/tiny_geometry/hf")
```

### Parameter Counts (8k vocab)

| Config | Geometry | Parameters |
| --- | --- | --- |
| `tiny_baseline` | off | 22,026,624 |
| `tiny_geometry` (Model A) | founding | 23,344,664 |
| `tiny_model_b` | later ladder | 29,436,544 |
| `small_geometry` (Model A) | founding | 49,000,186 |
| `small_model_b` | later ladder | 62,430,116 |
| `medium_geometry` (Model A) | founding | 57,961,260 |
| `medium_model_b` | later ladder | 74,077,176 |

### Realistic Target (Pass 1)

A successful free-GPU Pass 1 result is a matched TinyStories demonstration: better sample efficiency or lower long-sample repetition than the vanilla baseline. It is not a large-benchmark SOTA claim.

---

## License

`AGPL-3.0-or-later`. See [`LICENSE`](LICENSE) and [`docs/LICENSING.md`](docs/LICENSING.md). Commercial non-AGPL licenses are available — contact `donniebugden75@gmail.com`.
