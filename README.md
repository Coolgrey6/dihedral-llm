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

Live 3-column comparison arena: [dihedralcore.com/llm](https://www.dihedralcore.com/llm/) · Benchmarks: [`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md) · Paper: [`paper/dihedral_e8_paper.md`](paper/dihedral_e8_paper.md).
