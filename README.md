# Dihedral-E8

Bit-packed **E₈ lattice quantization** with a **high-bandwidth `DP4A` CUDA C++ decode engine**, **CUDA-graph static-cache decoding**, **`vLLM` custom quantization plugin**, and **fused Triton CUDA kernels** (`E8P` / `E8S` / `PackedE8Linear` / `PackedE8KVCache`) for LLM weights and KIVI KV-cache, with **exact RMSNorm gauge-spike folding**, **zero-copy QKV+MLP projection fusion**, **Block-8 Hessian-calibrated `GPTQ + E8P/E8S`**, OpenAI-compatible serving (`dihedral_serve.py --cudagraph`), and NVML-measured NVIDIA **A100-SXM4-80GB (70B)** and **Tesla T4 (8B)** hardware receipts.

- **Core quantization & serving stack:** `src/dihedral_llm/quant/e8p_codec.py` (2 KiB L1-resident `E8P` + Residual-E₈), `src/dihedral_llm/quant/e8s_codec.py` (`D₄⊕D₄` 1.50-bit / 1.75-bit `E8S`), `src/dihedral_llm/quant/csrc/e8p_cuda.cu` & `e8p_cuda.py` (v3 `DP4A` `uint2` 4 KiB LUT + fused warp-shuffle RHT+`int8` CUDA C++ engine reaching `811 GB/s` end-to-end / `960 GB/s` raw on A100), `src/dihedral_llm/quant/e8_cudagraph.py` (`CUDAGraphE8Decoder` over `StaticCache`), `src/dihedral_llm/quant/vllm_e8p.py` (`DihedralE8PConfig` / `DihedralE8PLinearMethod` vLLM plugin), `src/dihedral_llm/quant/e8p_triton.py` (Triton fallback), `src/dihedral_llm/quant/e8_fused.py` (zero-copy QKV + Gate/Up fusion), `src/dihedral_llm/quant/e8_kv_packed.py` & `e8_kv_triton.py` (real bit-packed `PackedE8KVCache` + fused zero-materialization KV attention), `src/dihedral_llm/quant/e8p_gptq.py` (unified Block-8 Cholesky `GPTQ + E8P/E8S`), and `src/dihedral_llm/quant/e8_packed.py` (`PackedE8Linear`).
- **Attribution & scope:** Pass 3–7 quantization (`src/dihedral_llm/quant/`) builds on classical E₈ lattice geometry and established quantization methods — Conway–Sloane $O(8)$ decoding (1982), QuIP#-style 2 KiB `E8P` codebooks (Tseng et al., 2024), GPTQ/LDLQ (Frantar et al., 2023), and KIVI KV-cache layout (Liu et al., 2024) — contributing our open-source `DP4A` CUDA C++ and Triton `E8P`/`E8S` kernels, CUDA-graph decoder, vLLM quantization plugin, exact RMSNorm gauge-spike folding, zero-copy QKV+MLP fusion, real bit-packed `PackedE8KVCache`, unified Block-8 `GPTQ`, and NVML hardware receipts. DihedralCore's original Series A/S priors (Green parity, 14-step clock, 600-cell/folding, and pure-math [Series S10](https://www.dihedralcore.com/series-s10)) live separately in `src/dihedral_llm/geometry/` (Pass 1–2 below).
- **License:** Dual-licensed under **AGPL-3.0-or-later** ([`LICENSE`](LICENSE), [`docs/LICENSING.md`](docs/LICENSING.md)) with commercial non-AGPL licenses available (`hello@greenaihosting.com`). Managed single-GPU private hosting, PDF/DOCX RAG, TOTP 2FA, HIPAA-ready safeguards, and live NVML Scope 3 certificates are hosted at **[GreenAIHosting.com](https://greenaihosting.com)**.

> **Deploy privately in 1 click on [GreenAIHosting.com](https://greenaihosting.com)** — flat dedicated pricing, unlimited seats, Zero Data Retention, HIPAA-ready safeguards, auto-sleep, and verified NVML energy receipts.

**Honest 4-Bit Baseline (`1× A100-SXM4-80GB`, `Llama-3.3-70B-Instruct`):**
Standard `vLLM 0.35.0` **AWQ-Marlin** (`casperhansen/llama-3.3-70b-instruct-awq`, `37.06 GiB`) hits `36.15 tok/s` (`B=1`, `399.4 W`, `11.05 J/tok`) and `135.15 tok/s` (`B=4`, `2.96 J/tok`).
Where **Dihedral-E₈** wins decisively is **3-bit and 2-bit lattice compression** (`29.89 GB` 3-bit 70B on a single 48 GB card with `6.08×` KV-cache, and squeezing **235B–671B MoE** models onto single GPUs).

**Multi-Model Streaming & MoE Packing (`Qwen3-32B`, `DeepSeek-R1-Distill-Llama-70B`, `Qwen3-235B-A22B`):**
```bash
# Zero-RAM shard-by-shard packing (runs on FREE Kaggle GPUs!)
python3 scripts/pack_model_streaming.py --model Qwen/Qwen3-32B --bits 3 --cleanup-shards --license apache-2.0

# Dense / MoE full-model packer (router/gate layers automatically kept FP16/BF16)
python3 scripts/pack_model_hf.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-70B --repo-id you/r1-70b-e8p --bits 3 4 --license mit --gptq --public
```

**Links:** [Interactive Hub & Receipts](https://www.dihedralcore.com/llm/) · [Live Llama-3.1-8B ZeroGPU Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-llama-arena) · [Qwen2.5-1.5B Adapter Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-arena) · [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) · [`paper/dihedral_e8_paper.md`](paper/dihedral_e8_paper.md) · [Kaggle Notebook](notebooks/kaggle_e8_quant_bench.ipynb) · [`docs/LICENSING.md`](docs/LICENSING.md) · [Fund GPU Benchmarks (Donate)](https://donate.stripe.com/4gM14ofxP8xVf2a8pU1kA00)

---

## Measured Hardware Receipts — Pass 7 (`Llama-3.3-70B-Instruct`, `2× → 1× A100-SXM4-80GB`)

`meta-llama/Llama-3.3-70B-Instruct` (`70.6B` params, `80` layers, `GQA 64/8`, native `bfloat16`, `131.42 GB` FP16/BF16) compressed with **exact RMSNorm folding (`160` norms)** + **Block-8 Cholesky `GPTQ-E8P`** (`128 × 1024` mixed C4 + WikiText-2 calibration with Llama-3 BOS sink, `damp=0.05`, `G=64`) and **zero-copy QKV + Gate/Up fusion** (`560 → 320` linears, **`−42.86%` kernel launches & RHT transforms per token**).

Pass 7 replaces the eager Triton GEMV with our **v3 `DP4A` CUDA C++ kernel** (`e8p_cuda.cu`: fused 64-pt warp-shuffle FWHT + per-group symmetric `int8` quant, `4 KiB` `uint2` LUT, 5-op SWAR conditional sign-flip, 1-cycle `__dp4a`) plus **full-model CUDA-graph decode** (`e8_cudagraph.py`, commit `0053c17`). On **`1× A100-SXM4-80GB`**, `Llama-3.3-70B-Instruct` now **beats `2× A100 FP16` simultaneously on hardware cost (`−50%` GPUs), speed (`+54.4%` at `B=1`, `+3.9%` at `B=4`), AND measured NVML GPU energy (`−52.0%` / `−53.4%` `J/token` at `B=1`, `−34.0%` at `B=4`)** with **zero PPL regression** (`pass7_llama70b_dp4a_cudagraph.json`, `pass6_llama70b_prod.json`):

| Variant & Backend (`Llama-3.3-70B-Instruct`) | GPUs | Alloc VRAM | WikiText-2 PPL (↓) | **B=1 tok/s** | **B=4 tok/s** | B=8 tok/s | **B=1 J/token** *(Δ vs 2× FP16)* | **B=4 J/token** *(Δ vs 2× FP16)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` baseline (`2× A100-SXM4`) | **2** *(OOMs on 1× 80 GB)* | 131.42 GB | **4.325** | 9.81 | 37.88 | **73.79** | 48.501 *(ref)* | 12.419 *(ref)* |
| `gptq_e8p_4b` — Pass 6 Triton Eager | 1 | 37.84 GB | 4.868 | 5.81 | 17.52 | 34.63 | 41.556 *(−14.3%)* | 21.474 *(+72.9%)* |
| **`gptq_e8p_4b` — Pass 7 `DP4A` CUDA C++** | **1** *(−50% GPUs)* | **37.79 GB** *(3.77×)* | **4.868** *(exact)* | **15.15** *(CUDA-Graph, **+54.4%**)* | **39.34** *(Eager, **+3.9%**)* | 39.62 *(Eager)* | **23.275 (−52.0%)** | **8.196 (−34.0%)** |
| `gptq_e8p_3b` — Pass 6 Triton Eager | 1 | 29.89 GB | 6.752 | 6.08 | 17.14 | 33.89 | 38.570 *(−20.5%)* | 20.935 *(+68.6%)* |
| **`gptq_e8p_3b` — Pass 7 `DP4A` CUDA C++** | **1** *(−50% GPUs)* | **29.89 GB** *(4.92×)* | **6.752** *(exact)* | **14.58** *(CUDA-Graph, **+48.6%**)* | **32.00** *(Eager)* | 33.59 *(Eager)* | **22.599 (−53.4%)** | **8.702 (−29.9%)** |

*(At `B=1`, `DP4A` Eager hits `13.03 tok/s` / `24.02 J/tok` on 4-bit and `13.23 tok/s` / `22.78 J/tok` on 3-bit, while CUDA-Graph eliminates Python launch overhead to reach `15.15` / `14.58 tok/s` (`2.61×` / `2.40×` faster than Pass 6 Triton). At `B=4/8`, Eager + `DynamicCache` outperforms `StaticCache` CUDA-Graph (`39.34` vs `32.71 tok/s` at `B=4`) because HF `StaticCache` SDPA scans all `1024` padded cache positions on every step. At `B=8` Eager, 4-bit runs at `6.64 J/tok` (`263.2 W`, within `+3.3%` of `2× A100 FP16`'s `6.43 J/tok` on half the GPUs).)*

### Full Pass 6–7 Performance Gains & Engineering Highlights

- **Beats `2× A100 FP16` on cost, speed, AND energy simultaneously:** Moves `Llama-3.3-70B-Instruct` off `2× A100-SXM4-80GB` (`$4.38/hr`) onto **`1× A100-SXM4-80GB` (`$2.19/hr`, −50% GPU spend)** while running **`+54.4%` faster at `B=1` (`15.15` vs `9.81 tok/s`)**, **`+3.9%` faster at `B=4` (`39.34` vs `37.88 tok/s`)**, and cutting measured NVML GPU energy by **`−52.0%` (`4-bit`) / `−53.4%` (`3-bit`) at `B=1`** and **`−34.0%` / `−29.9%` at `B=4`**. Both `37.79 GB` (4-bit) and `29.89 GB` (3-bit) also fit inside a **single 48 GB GPU** (`1× L40S` / `RTX 6000 Ada`, `−75%` GPU rental vs `2× A100`) with `10–18 GB` free for KV cache.
- **High-bandwidth `DP4A` CUDA C++ kernel (`3.19×` faster than Triton, `1.83×` faster than cuBLAS FP16 at `M=1`):** Across all 80 layers of `Llama-3.3-70B` (`M=1`, `bf16`, incl. fused warp-shuffle RHT + `int8` quant + split-K reduction), the v3 `DP4A` kernel finishes in **`50.0 ms`** (`4-bit`, `20.0 tok/s` ceiling; `gate_up_fused` `0.308 ms` = `810.7 GB/s`, `1.99×` faster than cuBLAS FP16; `down_proj` `0.176 ms` = `710.3 GB/s`, `1.78×` faster than FP16) vs `159.2 ms` Triton and `91.2 ms` cuBLAS FP16, with **zero WikiText-2 PPL loss** (`4.8676` and `6.7521` exact match to 4 decimals vs BF16 calibration).
- **Exact RMSNorm gauge-spike discovery (`900×` RTN PPL rescue):** Meta's `Llama-3.3-70B-Instruct` pairs near-zero RMSNorm weights (`6.94×10⁻⁶` in L0, `6.6×10⁻⁴` in L33) with massive `92.0–125.5` linear columns, blowing up 64-element group scales by `1,000×–5,000×` (`7,281.43` pre-fold 4-bit RTN PPL). Exact folding (`RMSNorm(x; γ) @ Wᵀ = RMSNorm(x; 1) @ (W·γ)ᵀ`, `160` norms folded) drops `L0 v_proj` max **`92.0 → 0.018` (`5,111×`)**, `L33 gate_proj` **`125.5 → 0.101` (`1,243×`)**, layer-0 4-bit RTN error **`138.1% → 8.03%`**, and full-model 4-bit RTN PPL **`7,281.43 → 8.093` (`900×` lower)** before GPTQ brings it down to **`4.868`**. Folded norms reset automatically on `load_packed_e8_layers` + `install_submodules`.
- **Clean verified generation on both 4-bit & 3-bit (under `DP4A` + CUDA-Graph):** Both bundles pass all three held-out coding & arithmetic prompts cleanly in English (`fwht_numpy` normalized in-place FWHT, O(1) thread-safe doubly-linked `LRUCache` without `OrderedDict`, and exact step-by-step `muffin_math` `96 − 45 = 51`).
- **4.1× faster offline calibration & `vLLM` quantization plugin:** Bit-exact Triton encoder `encode_e8p_16bit_triton` (`31.6×` faster than PyTorch: `0.16 ms` vs `5.17 ms`, `max_dq=0.0`) + batched block-8 diagonal inversion cut 70B layer packing from `87.4s → 21.5s`. `src/dihedral_llm/quant/vllm_e8p.py` exposes `DihedralE8PConfig` & `DihedralE8PLinearMethod` (`11/11` live A100 kernel & plugin parity tests passed).
- **70B GQA (`64/8`) real bit-packed KV-cache (`kv_attn_gqa`):** Cuts real GPU KV memory from `128.0 MB/layer → 21.06 MB` at `32K` context (**`6.08×`** cut at 2-bit; `29.05 MB` = **`4.41×`** at 3-bit) with flat `0.77 ms` decode latency from `1K → 16K` and a flatter `16K → 32K` slope (`+0.27 ms` vs FP16 SDPA `+0.31 ms`).

### Why Choose This Build?

| Priority | Why Dihedral-E₈ `GPTQ-E8P` + `DP4A` Fits | Which Variant / Mode to Pick |
|---|---|---|
| **Cut 70B GPU spend 50–75% AND beat `2× A100 FP16` speed** | Moves `Llama-3.3-70B-Instruct` off `2× A100` onto **`1× A100` (`−50%` GPUs)** while running **`+54.4%` faster at `B=1` (`15.15 tok/s`)** and **`+3.9%` faster at `B=4` (`39.34 tok/s`)** — or fits on a single 48 GB GPU (`−75%` rental). | **`e8p_4b_gptq`** (`37.79 GB`, PPL `4.868`) with `--cudagraph` for `B=1` interactive latency or Eager for `B=4..8` batching. |
| **Slash real GPU electricity (`J/token`) in half** | Cuts NVML-measured `J/token` by **`−52.0%` (`4-bit`) to `−53.4%` (`3-bit`)** at `B=1` and **`−34.0%` / `−29.9%`** at `B=4` on A100 (**−36.8% to −37.4%** on 8B T4). | **`e8p_3b_gptq`** (`29.89 GB`, `22.60 J/tok`, `−53.4%`) for lowest energy & maximum 48 GB KV-cache headroom. |
| **Higher 8D lattice fidelity at 2–4 bits** | 2 KiB L1-resident E₈ sphere-packing geometry beats matched RHT-scalar quantization by **−30% to −57%** excess PPL across 2–4 bits and pairs natively with `6.08×` bit-packed `PackedE8KVCache`. | Both `4-bit` and `3-bit` share the same `4 KiB` `DP4A` LUT + zero-copy fused QKV/MLP engine. |
| **Drop-in OpenAI API + `vLLM` plugin** | Auto-JIT compiles `e8p_cuda.cu` on first call (clean Triton fallback if `nvcc` is unavailable), includes `dihedral_serve.py --cudagraph`, `vllm_e8p.py`, and auto-applied RMSNorm folding. | `pip install git+https://github.com/Coolgrey6/dihedral-llm.git` |

*Honest trade-offs:* At larger batch sizes (`B >= 8`), `2× A100 FP16` (`73.79 tok/s`) still outpaces single-GPU `e8p_4b` (`39.62 tok/s`) because `M=8` currently stays on the `DP4A` GEMV kernel before switching to `e8p_dequant_t_cuda` + Tensor Cores at `M > 8`; tuning the Tensor-Core crossover to `M >= 6` and integrating paged attention into `vLLM` will lift high-batch throughput further. Likewise, `CUDAGraphE8Decoder` currently targets `B=1` interactive decode (`+16.3%` over Eager) while Eager + `DynamicCache` wins `B >= 4` because HF `StaticCache` attends over the full padded `max_cache_len`.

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

Serve any packed model behind an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/health`) with the `DP4A` CUDA C++ kernel and optional `B=1` CUDA-graph capture:

```bash
python3 scripts/dihedral_serve.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3 --fuse --cudagraph --port 8000
```

Or register the `vLLM` quantization plugin (`quantization="dihedral_e8p"`):

```python
from dihedral_llm.quant.vllm_e8p import register_vllm_dihedral_e8p

register_vllm_dihedral_e8p()
```

Verify and reproduce benchmarks:

```bash
# Run test suite (local + CUDA DP4A/Triton tests)
python -m pytest tests/test_e8_quant.py tests/test_e8_packed.py tests/test_e8p_kernel.py tests/test_e8p_gptq.py tests/test_e8s_codec.py tests/test_pass5.py -q

# Pass 7: DP4A CUDA C++ microbench (vs Triton & cuBLAS FP16) + end-to-end 70B Eager & CUDA-Graph NVML receipts
python3 scripts/bench_e8p_cuda_kernel.py --mode all --model meta-llama/Llama-3.3-70B-Instruct --hf-packed-repo <your-packed-repo> --bits 4 3 --out pass7_llama70b_dp4a_cudagraph.json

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

**Real next milestones:** Full `vLLM` PagedAttention end-to-end serving benchmarks (lifting `B >= 8` throughput via paged KV + Tensor-Core crossover tuning at `M >= 6`), standalone unquantized-head (`embed_tokens`/`lm_head`) bundle export for ~10-second cold starts without pulling the base BF16 shards, short-context CUDA-graph `packed_e8p_kv_attention`, and `Qwen2.5-Coder-32B` / `DeepSeek-R1-Distill-32B` bundles.

---

## Support Open-Source GPU Benchmarks

The open-source kernel stack, quantization tooling, benchmark harnesses, and small-model demos remain **free and open**. If these `DP4A` CUDA / Triton kernels or hardware receipts help your research or lower your GPU spend, you can make a voluntary contribution to fund cloud A100/H100 benchmarks (`Llama-3.3-70B`, `Qwen2.5-Coder-32B`, and `vLLM` PagedAttention integration):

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

**Contact:** `hello@greenaihosting.com` — include your target model, GPU fleet, and latency/memory constraints.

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

`AGPL-3.0-or-later`. See [`LICENSE`](LICENSE) and [`docs/LICENSING.md`](docs/LICENSING.md). Commercial non-AGPL licenses are available — contact `hello@greenaihosting.com`.
