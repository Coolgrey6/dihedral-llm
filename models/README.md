# Model cards

This directory holds architecture cards for the published configs. Weights are **not** committed. After training, copy `runs/<name>/hf` here or upload that folder to the Hugging Face Hub.

| Card | Config | Geometry | Trainable params |
| --- | --- | --- | --- |
| `tiny-baseline` | `configs/tiny_baseline.yaml` | off | 22,026,624 |
| `tiny-geometry` | `configs/tiny_geometry.yaml` | Model A | 23,344,664 |
| `tiny-model-b` | `configs/tiny_model_b.yaml` | Model B | 29,436,544 |
| `small-geometry` | `configs/small_geometry.yaml` | Model A | 49,000,186 |
| `small-model-b` | `configs/small_model_b.yaml` | Model B | 62,430,116 |
| `medium-geometry` | `configs/medium_geometry.yaml` | Model A | 57,961,260 |
| `medium-model-b` | `configs/medium_model_b.yaml` | Model B | 74,077,176 |

GPT-2's 50,257-token embedding table dominates the tiny models. For a true ~20M run, train an 8k BPE with `scripts/prepare_data.py --train-tokenizer` and set `vocab_size` accordingly.

Load a saved run:

```python
from dihedral_llm import DihedralForCausalLM
from transformers import AutoTokenizer

model = DihedralForCausalLM.from_pretrained("runs/tiny_geometry/hf")
tok = AutoTokenizer.from_pretrained("runs/tiny_geometry/hf")
```
