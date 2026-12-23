# Ablation plan

The claim under test is narrow: with matched parameters, tokenizer, data, and steps, do Dihedral Core biases improve TinyStories validation loss, sample efficiency, or long-sample repetition?

Do not compare a 8k-vocab geometry run against a public 10k-vocab TinyStories baseline. Keep the tokenizer fixed.

## Primary comparison

| Run | Config | Geometry |
| --- | --- | --- |
| Baseline | `configs/tiny_baseline.yaml` | off |
| Model A | `configs/tiny_geometry.yaml` | founding stack |
| Model B | `configs/tiny_model_b.yaml` | founding stack + later-ladder modules |

Train both for the same `max_steps` (start with 4000). Then:

```bash
python scripts/compare_runs.py \
  --baseline runs/tiny_baseline/history.json \
  --model-a runs/tiny_geometry/history.json \
  --model-b runs/tiny_model_b/history.json

python scripts/evaluate.py --checkpoint runs/tiny_geometry/hf --out runs/eval_geometry.json
python scripts/evaluate.py --checkpoint runs/tiny_baseline/hf --out runs/eval_baseline.json
```

Record:

- validation loss at equal steps
- step at which validation loss first drops below a shared threshold
- `repeat_3` and `loop_16` on 256- and 1024-token samples
- qualitative samples from the same prompts

## Module ablations

Start from `tiny_geometry.yaml` and flip one flag at a time. Keep width, depth, vocab, and steps fixed.

| ID | Change | Question |
| --- | --- | --- |
| Q | `use_soft_quant: true`, all other geometry flags false (`configs/ablation_quant_only.yaml`) | Does root quantization alone help? |
| G | only `use_geom_attn_bias: true` | Does Gram / shell / parity bias help? |
| C | only `use_clock_gate: true` | Does the 14-step residual gate help? |
| P | only `use_parity_gate: true` | Does Green/shell gating help? |
| F | quant + `use_fold: true` | Does the Theory III window help beyond quantization? |
| M | full stack + `use_graph_mp: true` | Does adjacency message passing help enough to pay for itself? |
| R | full stack + `residual_loss_weight: 0.01` | Does the matching-residual regularizer help? |
| Bχ | Model B with only `use_chi_bias` / `use_crossing_bias` | Do later labels help beyond Green/shell bias? |
| BM | Model B with only `use_same_sign_mp` or `use_cell600_mp` | Does same-sign or 600-cell passing help? |
| BW | Model B + `use_wave_clock: true` | Does the exploratory S1 sine clock beat the triangle? |

A useful geometry result is a gain that survives Q+G, not a gain that appears only when every module is on.

## Sweep before the long run

```bash
python scripts/sweep.py --sweep configs/sweep.yaml
```

Sweep learning rate, `geom_bias_scale`, `quant_temperature`, and `clock_gate_scale` for 400 steps. Promote the best short-run setting to the 4000-step comparison. Short sweeps rank settings; they do not replace the matched long run.

## What would count as a negative result

- Geometry validation loss is worse than baseline at equal steps
- Geometry wins loss but loops earlier on long samples
- Gains vanish when the tokenizer or seed is changed

Publish the negative result with the same receipts. The geometry is a prior, not a guarantee.

## Seeds and variance

Run at least two seeds for A and B if the free-GPU budget allows. TinyStories loss on short runs is noisy. A 0.02 validation-loss gap on one seed is not a finding.
