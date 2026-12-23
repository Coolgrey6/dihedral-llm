# Free compute and data strategy

This project is sized for free GPUs. The goal is a strong small-model demonstration, not a large-benchmark SOTA claim.

## Hardware

| Venue | Typical GPU | Session | Weekly budget | Use |
| --- | --- | --- | --- | --- |
| Google Colab free | T4 16 GB | ~12 h, idle timeout | opportunistic | first TinyStories runs |
| Kaggle free | P100 or 2× T4 | 12 h | ~30 GPU-hours | longer matched ablations |
| Hugging Face | CPU Spaces free | n/a | n/a | later Gradio demo |
| Local Apple Silicon | M-series MPS | overnight | n/a | tiny 4000-step triple if a T4 is unavailable |

T4 fp16 is the design point. Keep sequence length 512 until a tiny run is stable. Turn on gradient checkpointing. Save every 200 steps.

## Persistence

Free sessions die. Write checkpoints to storage you control:

- **Colab:** mount Google Drive and set `train.output_dir` to `/content/drive/MyDrive/dihedral-llm/runs/...`
- **Kaggle:** write to `/kaggle/working`, then save that folder as a Kaggle Dataset, or push `hf/` to the Hub
- **Hub:** `huggingface-cli upload <user>/dihedral-e8-tiny runs/tiny_geometry/hf`

Resume with:

```bash
python scripts/train.py --config configs/tiny_geometry.yaml --resume
```

`--resume` looks for `last.pt` or the latest `step_*.pt` in `output_dir`.

## Data

Start with TinyStories (`roneneldan/TinyStories`). It is small, free, and the right place to see whether a geometric bias changes coherence.

Then switch configs, not code:

- `configs/fineweb_edu.yaml` → `HuggingFaceFW/fineweb-edu` sample-10BT
- `configs/openhermes.yaml` → `teknium/OpenHermes-2.5`

Streaming is on by default so a free disk does not need the full corpus.

Train the 8k tokenizer once:

```bash
python scripts/prepare_data.py --train-tokenizer --vocab-size 8192 --out artifacts/tokenizer_8k
```

If that directory is missing, training falls back to GPT-2 and the parameter count rises by about 16M.

## Realistic expectations

A 4000-step tiny run on a T4 is a demonstration, not a finished language model. Expect:

- readable TinyStories-style samples after a few thousand steps
- a fair geometry-vs-baseline comparison at equal tokens
- noisy metrics if you stop at a few hundred steps

Do not expect FineWeb-Edu perplexity to match a 1B model. If geometry helps, the first place it should show is sample efficiency and repetition on TinyStories.

## Notebooks

- `notebooks/colab_train.ipynb`
- `notebooks/kaggle_train.ipynb`
- `notebooks/geometry_explorer.ipynb`
- `notebooks/eval_compare.ipynb`

## After free tiers

See `docs/ROADMAP.md`. The next paid step is a single 24 GB GPU for the small 49M matched pair at 20k–50k steps, still on TinyStories, before any FineWeb-Edu scale-up.
