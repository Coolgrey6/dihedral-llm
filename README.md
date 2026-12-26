# Dihedral-E8

Bit-packed **E₈ lattice quantization** and **fused Triton CUDA decode kernels** (`E8P` / `PackedE8Linear`) for LLM weights and KIVI KV-cache, with **Block-8 Hessian-calibrated `GPTQ + E8P`** and NVML-measured NVIDIA Tesla T4 hardware receipts.

- **Core quantization stack:** `src/dihedral_llm/quant/e8p_codec.py` (2 KiB L1-resident `E8P` + Residual-E₈), `src/dihedral_llm/quant/e8p_triton.py` (fused Triton CUDA decode-GEMV), `src/dihedral_llm/quant/e8p_gptq.py` (Block-8 Cholesky `GPTQ + E8P`), `src/dihedral_llm/quant/e8_packed.py` (`PackedE8Linear`), and `src/dihedral_llm/quant/e8_quant.py` / `e8_triton.py` (branchless Conway–Sloane $O(8)$ Voronoi codec).
- **Attribution & scope:** Pass 3 quantization (`src/dihedral_llm/quant/`) builds on classical E₈ lattice geometry and established quantization methods — Conway–Sloane $O(8)$ decoding (1982), QuIP#-style 2 KiB `E8P` codebooks (Tseng et al., 2024), GPTQ/LDLQ (Frantar et al., 2023), and KIVI KV-cache layout (Liu et al., 2024) — contributing our open-source 3-bit `E8P + E8_240` / 4-bit `E8P + E8P` Triton CUDA kernels, Block-8 `GPTQ + E8P`, and NVML hardware receipts. DihedralCore's original Series A priors (Green parity, 14-step clock, 600-cell/folding) live separately in `src/dihedral_llm/geometry/` (Pass 1–2 below).
- **License:** Open-source under `AGPL-3.0-or-later` ([`LICENSE`](LICENSE), [`docs/LICENSING.md`](docs/LICENSING.md)). Commercial non-AGPL licenses are available for proprietary products and hosted services.

**Links:** [Interactive Hub & Receipts](https://www.dihedralcore.com/llm/) · [Live Llama-3.1-8B ZeroGPU Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-llama-arena) · [Qwen2.5-1.5B Adapter Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-arena) · [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) · [`paper/dihedral_e8_paper.md`](paper/dihedral_e8_paper.md) · [Kaggle Notebook](notebooks/kaggle_e8_quant_bench.ipynb) · [`docs/LICENSING.md`](docs/LICENSING.md)

---

## Measured Hardware Receipts (NVIDIA Tesla T4, NVML)

`meta-llama/Llama-3.1-8B-Instruct` end-to-end generation (`codec=e8p`, `G=64`, commit `540c781`, 128 tokens × 2 runs, total GPU power sampled via NVML `GPUPowerSampler` across all active GPUs):

| Format | GPUs | VRAM Alloc (MB) | Peak VRAM (MB) | tok/s | Total Power (W) | J/token | Wh/1K tok | Δ Energy vs FP16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | **2** *(OOMs on 1× 15 GB T4)* | 15,324.8 | 15,368.1 | 14.6 | 122.6 | 8.374 | 2.326 | ref |
| **`e8_3b`** (`E8P + E8_240`) | **1** *(2× fewer GPUs)* | **4,782.7** *(3.20× less)* | **4,902.1** | 9.2 | **66.9** *(−45.4%)* | **7.303** | **2.029** | **−12.8%** |
| **`e8_4b`** (`E8P + E8P`) | **1** *(2× fewer GPUs)* | **5,589.2** *(2.74× less)* | **5,705.2** | 8.7 | **66.7** *(−45.6%)* | **7.693** | **2.137** | **−8.1%** |

**Single-layer decode (`M=1`, CUDA Triton `e8p` vs cuBLAS `fp16`):**
- `14336×4096` MLP (`Llama-3.1-8B` run, commit `540c781`): `e8_3b` `0.493 ms` (**`0.91×` cuBLAS FP16** at `4.92×` smaller); `e8_4b` `0.564 ms` (`0.80×` FP16 at `3.76×` smaller); `fp16` `0.451 ms`.
- `11008×4096` (`Qwen2.5-1.5B` run, commit `6e132e1`): `e8_2b` `0.347 ms` (**`1.00×` cuBLAS FP16** at `7.11×` smaller, 6.3× faster than Voronoi v2 `2.184 ms`); `e8_3b` `0.371 ms` (`0.94×` FP16); `e8_4b` `0.418 ms` (`0.83×` FP16).

**Honest hardware limits:**
- **`Qwen/Qwen2.5-1.5B-Instruct` (commit `6e132e1`, 1× T4):** Because FP16 already fits on 1× T4 (`2,953.5 MB`), Python dispatch and per-layer launch overhead cap `tok/s` (`12.6 vs 26.5`), raising `J/token` (`3.467–3.861 vs 2.464`) despite `−25.8%` to `−32.8%` lower live Watts (`43.8–48.4 vs 65.2 W`). The energy win flips strongly positive once models cross single-GPU VRAM capacity (`Llama-3.1-8B`: 2× T4 → 1× T4).
- **Blackwell `NVFP4`:** Native 4-bit Tensor Cores on NVIDIA B200/GB200 win dense 4-bit compute in silicon. E₈ targets 2–3 bit KV-cache, calibrated 3-bit weights, and existing H100/H200/A100/T4/edge fleets lacking native sub-4-bit hardware.

---

## Quantization Accuracy (`GPTQ + E8P`, Zero-Shot Weights, & KIVI KV-Cache)

All comparisons match bit budgets, group size, randomized Walsh-Hadamard rotation (`RHT`), scale refinement (weights), and KIVI layout + sink tokens (KV-cache). Zero-shot weight and KV-cache PPL/GSM8K numbers below are simulated (fake) quantization in PyTorch; Block-8 `GPTQ + E8P` executes directly on the bit-packed `e8p_triton.py` kernel.

### Block-8 Hessian-Calibrated `GPTQ + E8P` (`meta-llama/Llama-3.1-8B-Instruct`, 3-bit)

Calibrated on `64 × 512` `wikitext-2-raw-v1` train chunks (`damp=0.01`, `refine_scale=True`, `G=64`), evaluated on held-out `32 × 512` test chunks (`224` packed linear layers, `13,312.0 MB → 2,704.0 MB` = **`4.923×`**, `3.25` eff. bpp, `4,763.2 MB` live 1× T4 VRAM):

- **WikiText-2 Test PPL:** **`9.890`** (`FP16 = 9.072`) — **`−81.8%` excess PPL vs 3-bit `rot_scalar` (`13.568`)** and **`−65.1%` vs 3-bit E₈ RTN (`11.416`)**, near 4-bit `rot_scalar` (`9.782`) with 25% less weight memory.
- **Hessian error reduction:** **`−69.11%`** overall across all 224 layers vs RTN (layer 1: `−83.4%`, layer 2: `−88.8%`, layer 32: `−77.7%`).
- **Diagnostic chat prompts (1× T4 NVML):** Eliminates both earlier 3-bit RTN chat refusals (`sphere_packing`: 160 tok, `66.9 W`, `7.314 J/tok`; `general_history`: 160 tok, `66.7 W`, `7.340 J/tok`, citing Korkine & Zolotarev 1877; `math_word_problem`: 149 tok, `66.8 W`, `7.350 J/tok`). *Honest limit:* `sqrt_pi` (122 tok, `66.6 W`, `7.409 J/tok`) still starts slightly wobbly vs 4-bit `E8P`'s exact 11 digits.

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

stats = pack_model_linear_weights(model, bits=3, group_size=64, codec="e8p")
```

Verify and reproduce benchmarks:

```bash
# Run test suite
python -m pytest tests -q

# Real VRAM, GPU count, tok/s & NVML Joules/token on CUDA
python scripts/bench_e8_kernel.py --model meta-llama/Llama-3.1-8B-Instruct --codec e8p --bits 3 4 --out e8p_kernel_llama31_8b.json

# Block-8 Hessian-calibrated GPTQ + E8P (3-bit Llama-3.1-8B: 9.890 PPL, -69.11% H-err)
python scripts/bench_e8p_gptq.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3 --nsamples 64

# Capture multi-prompt side-by-side receipts (with SHA-256 hashes)
python scripts/capture_llama_demo.py --out llama_demo_data.json

# Simulated O(8) weight & KIVI KV-cache sweeps (synthetic, weights, kv)
python scripts/bench_e8_quant.py --mode synthetic adapter
python scripts/bench_e8_quant.py --mode weights --model Qwen/Qwen2.5-1.5B-Instruct --bits 2 3 4 --refine-scale --gsm8k-n 200
python scripts/bench_e8_quant.py --mode kv --model Qwen/Qwen2.5-1.5B-Instruct --bits 2 3 4 --kv-layout per_channel --k-group-size 32 --sink-tokens 4 --gsm8k-n 200
```

**Real next milestones:** batched A100/H100/L40S throughput benchmarks, end-to-end `vLLM`/FlashAttention KV-cache fusion, calibrated 2-bit weights, and 70B-class evaluation.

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
