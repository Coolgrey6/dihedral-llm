# Dihedral-E8

A small decoder-only language model with optional inductive biases taken from Donald Bugden’s Dihedral Core notes: the E₈ root lattice, the two icosian shells, Green-parity labels, the 14-step dimensional clock, and lattice-folding weights.

The geometry is a prior. It is not a physical claim. With `use_geometry: false` the same code is a matched vanilla transformer.

## What is implemented

- Frozen census: 240 roots of length √2, Gram spectrum, 56-regular root graph, adjacency eigenvalues 56, 28, 8, −2, −4
- Elser–Sloane projection to shells \(\mathcal{I}_0 \cup \varphi\mathcal{I}_0\)
- Quaternionic map \(q \mapsto q^2 + C(\varphi)\) and median Green labels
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

## Setup

Python 3.9+ and a CUDA GPU are the intended training environment. CPU is enough for geometry checks and smoke tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Verify the frozen geometry before training:

```bash
python scripts/verify_geometry.py
python -m pytest tests -q
python scripts/smoke_train.py
```

Expected certificates include 240 roots, 6,720 edges, Green agreement on 224/240 projected roots, and edge correlation \(+3/28\).

## Tokenizer

Default configs use an 8k BPE so the tiny models stay near 22–23M parameters:

```bash
python scripts/prepare_data.py --train-tokenizer --vocab-size 8192 --out artifacts/tokenizer_8k
```

If that directory is missing, training falls back to GPT-2 and the parameter count rises. `configs/tiny_gpt2.yaml` is the explicit GPT-2 path.

## Train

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

## Evaluate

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

## Notebooks

| Notebook | Use |
| --- | --- |
| `notebooks/colab_train.ipynb` | Colab T4, Drive checkpoints, resume |
| `notebooks/kaggle_train.ipynb` | Kaggle P100 / dual T4, weekly quota |
| `notebooks/geometry_explorer.ipynb` | Recompute the census |
| `notebooks/eval_compare.ipynb` | Read history and eval JSON |
| `notebooks/kaggle_e8_quant_bench.ipynb` | Fast $O(8)$ E₈ weight & KIVI KV-cache quantization (`Qwen2.5-1.5B` & `3B`) |

## Website

Static pages for a subdirectory or subdomain of [dihedralcore.com](https://www.dihedralcore.com):

```bash
python3 -m http.server 8080 --directory website
```

Open `http://127.0.0.1:8080`. After a checkpoint exists, the generation demo is:

```bash
pip install gradio
python scripts/demo_gradio.py --checkpoint runs/tiny_geometry/hf
```

## Hugging Face

`DihedralForCausalLM` subclasses `PreTrainedModel`. A finished run writes `runs/<name>/hf`, which can be uploaded to the Hub and later wrapped in a Space.

```python
from dihedral_llm import DihedralForCausalLM
from transformers import AutoTokenizer

model = DihedralForCausalLM.from_pretrained("runs/tiny_geometry/hf")
tok = AutoTokenizer.from_pretrained("runs/tiny_geometry/hf")
```

## Parameter counts (8k vocab)

| Config | Geometry | Parameters |
| --- | --- | --- |
| `tiny_baseline` | off | 22,026,624 |
| `tiny_geometry` (Model A) | founding | 23,344,664 |
| `tiny_model_b` | later ladder | 29,436,544 |
| `small_geometry` (Model A) | founding | 49,000,186 |
| `small_model_b` | later ladder | 62,430,116 |
| `medium_geometry` (Model A) | founding | 57,961,260 |
| `medium_model_b` | later ladder | 74,077,176 |

## Realistic target

A successful free-GPU result is a matched TinyStories demonstration: better sample efficiency or lower long-sample repetition than the vanilla baseline. It is not a large-benchmark SOTA claim.

## License

AGPL-3.0-or-later. See [`LICENSE`](LICENSE) and [`docs/LICENSING.md`](docs/LICENSING.md).

## Fast $O(8)$ E₈ Quantization (Weights & KIVI KV-Cache)

Branchless Conway–Sloane $O(8)$ E₈ nearest-lattice-point decoder with strict E₈ theta-series bit caps (`||q||^2 <= 2K(b)`) and Randomized Walsh-Hadamard rotation (`RHT`), tested calibration-free on `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`:

- **1.5B KIVI KV-cache (2-bit):** `10.994` PPL / `30.5%` GSM8K vs `13.090` / `21.5%` (`rot_scalar`) and `44.995` / `1.0%` (`scalar`)
- **1.5B KIVI KV-cache (3-bit):** `9.065` PPL / `40.0%` GSM8K — beats 4-bit KIVI `scalar` (`9.154` / `38.5%`)
- **3B KIVI KV-cache (2-bit PPL):** `9.355` vs `11.445` (`rot_scalar`, **−55.0% excess PPL**) and `28.449` (`scalar`) · **3-bit PPL:** `7.862` vs `8.076` (`rot_scalar`, beats 4-bit `scalar` `7.913`)
- **1.5B Weights (3-bit, `n=200`):** `16.151` PPL / `29.5%` GSM8K vs `18.707` / `27.0%` (`rot_scalar`) and `68.721` / `0.5%` (`scalar`)
- **3B Weights (`n=200`):** **3-bit E₈ `18.754` PPL / `41.0%` GSM8K** (only coherent method; `rot_scalar` `113.659`) · **4-bit E₈ `11.298` PPL / `46.5%` GSM8K** (FP16 `47.0%`, `rot_scalar` `41.5%`, **−57.2% excess PPL**)
- **`Llama-3.1-8B-Instruct` Weights (PPL):** **3-bit Block-8 `GPTQ + E8P` `9.890`** (`−69.11%` Hessian error, **`−81.8%` excess PPL vs 3b `rot_scalar` `13.568`**, `−65.1%` vs 3b E₈ RTN `11.416`, `4,763.2 MB` 1× T4, fixes both 3b chat refusals!) · **3-bit E₈ RTN `11.416`** (`−47.9%`, beats 4b `scalar` `26.177` by >2.2×) · **4-bit E₈ RTN `9.473`** (`−43.5%`)
- **`Llama-3.1-8B-Instruct` KIVI KV-cache (PPL):** **2-bit E₈ `7.722`** vs `8.057` (`rot_scalar`, **−29.9% excess PPL**, −53.5% vs `scalar` `8.626`) · **3-bit E₈ `7.082`** vs `7.134` (**−26.4%**) · 4-bit tie (`6.985` vs `6.984`)

```bash
python scripts/bench_e8_quant.py --mode synthetic adapter
python scripts/bench_e8_quant.py --mode weights --model Qwen/Qwen2.5-1.5B-Instruct --bits 2 3 4 --refine-scale --gsm8k-n 200
python scripts/bench_e8_quant.py --mode kv --model Qwen/Qwen2.5-1.5B-Instruct --bits 2 3 4 --kv-layout per_channel --k-group-size 32 --sink-tokens 4 --gsm8k-n 200
```

### Real Bit-Packed E₈ / `E8P` Codec & Fused Triton CUDA Kernel

Zero-LUT `E₈ / 2^b E₈` Voronoi bit-packing (`e8_packed.py`, `e8_triton.py`) and **2 KiB L1-resident `E8P` + Residual-E₈** (`e8p_codec.py`, `e8p_triton.py`) with exact RHT activation folding (`PackedE8Linear`), freeing FP16 weights from VRAM.

**Measured on NVIDIA Tesla T4 (`meta-llama/Llama-3.1-8B-Instruct`, `codec=e8p`, `G=64`, NVML total GPU power, commit `540c781`):**
- **`fp16`:** **2 GPUs** · `15,324.8 MB` alloc · `14.6 tok/s` · `122.6 W` · `8.374 J/token` (`2.326 Wh/1K tok`)
- **`e8_3b`:** **1 GPU (2× fewer GPUs)** · **`4,782.7 MB` (`3.20×` less)** · `9.2 tok/s` · **`66.9 W` (−45.4%)** · **`7.303 J/token` (−12.8% real GPU energy)** (`2.029 Wh/1K tok`)
- **`e8_4b`:** **1 GPU (2× fewer GPUs)** · **`5,589.2 MB` (`2.74×` less)** · `8.7 tok/s` · **`66.7 W` (−45.6%)** · **`7.693 J/token` (−8.1% real GPU energy)** (`2.137 Wh/1K tok`)
- Single-layer `14336×4096` MLP: `e8_3b` `0.493 ms` (**`0.91×` cuBLAS FP16** at `4.92×` smaller); `11008×4096` (`Qwen2.5-1.5B` run): `e8_2b` `0.347 ms` (**`1.00×` FP16** at `7.11×` smaller, 6.3× faster than Voronoi v2).
- *Honest note:* On small `Qwen2.5-1.5B` (which already fits on 1× T4 in FP16), Python/per-layer launch overhead caps `tok/s` (`12.6 vs 26.5`), raising `J/token` (`3.467–3.861 vs 2.464`) despite ~26–33% lower live Watts (`43.8–48.4 vs 65.2 W`). The energy win flips strongly positive once models cross single-GPU VRAM capacity.

```python
from dihedral_llm.quant import pack_model_linear_weights
stats = pack_model_linear_weights(model, bits=3, group_size=64, codec="e8p")
# Benchmark real VRAM, GPU count, tok/s & NVML Joules/token on CUDA:
# python scripts/bench_e8_kernel.py --model meta-llama/Llama-3.1-8B-Instruct --codec e8p --bits 3 4 --out e8p_kernel_llama31_8b.json
# Capture multi-prompt side-by-side receipts (with SHA-256 hashes) for the web demo:
# python scripts/capture_llama_demo.py --out llama_demo_data.json
# Calibrate Block-8 Hessian GPTQ + E8P (cuts 3-bit Llama-3.1-8B PPL to 9.890, -69.1% H-err):
# python scripts/bench_e8p_gptq.py --model meta-llama/Llama-3.1-8B-Instruct --bits 3 --nsamples 64
```

## Quickstart (Drop-In E₈ Adapter)

```bash
pip install git+https://github.com/Coolgrey6/dihedral-llm.git
```

```python
from transformers import AutoModelForCausalLM
from dihedral_llm.adapters import attach_adapters

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
# Swap kind="e8" vs kind="control" for exact parameter-matched A/B testing
adapters = attach_adapters(model, kind="e8", rank=16, freeze_base=True)
```

Live arenas: [dihedralcore.com/llm](https://www.dihedralcore.com/llm/) · [Llama-3.1-8B ZeroGPU E8P Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-llama-arena) · [Qwen2.5-1.5B Adapter Arena](https://huggingface.co/spaces/you-are-ok-enough/dihedral-e8-arena) · Benchmarks: [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) · Paper: [`paper/dihedral_e8_paper.md`](paper/dihedral_e8_paper.md).
