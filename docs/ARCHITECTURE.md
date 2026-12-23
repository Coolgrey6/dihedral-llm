# Architecture: Dihedral-E8

Dihedral-E8 is a decoder-only transformer whose geometry modules can be switched off. With every geometry flag false, the network is a matched vanilla baseline: RoPE, RMSNorm, SwiGLU, tied embeddings.

Target size is 20–80M parameters so a free T4 can train a useful TinyStories checkpoint.

## Default sizes

| Config | Vocab | \(d_{\text{model}}\) | Layers | Heads | FFN | Seq | Trainable params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tiny_baseline` | 8192 | 384 | 8 | 6 | 1536 | 512 | 22,026,624 |
| `tiny_geometry` (Model A) | 8192 | 384 | 8 | 6 | 1536 | 512 | 23,344,664 |
| `tiny_model_b` | 8192 | 384 | 8 | 6 | 1536 | 512 | 29,436,544 |
| `small_baseline` | 8192 | 512 | 10 | 8 | 2048 | 512 | 46,148,096 |
| `small_geometry` (Model A) | 8192 | 512 | 10 | 8 | 2048 | 512 | 49,000,186 |
| `small_model_b` | 8192 | 512 | 10 | 8 | 2048 | 512 | 62,430,116 |
| `medium_baseline` | 8192 | 512 | 12 | 8 | 2048 | 1024 | 54,538,752 |
| `medium_geometry` (Model A) | 8192 | 512 | 12 | 8 | 2048 | 1024 | 57,961,260 |
| `medium_model_b` | 8192 | 512 | 12 | 8 | 2048 | 1024 | 74,077,176 |

Exact counts are printed by `scripts/count_params.py`. Geometry adds only small projections (\(d \leftrightarrow 8\)) and a handful of scalars, so a geometry run and its baseline stay matched if they share width, depth, and vocab.

## Forward path

```
tokens
  → token embedding
  → [optional clock-scaled embedding]
  → N × DecoderBlock
        RMSNorm → causal attention (+ optional geometric bias)
        residual × clock gate
        RMSNorm → SwiGLU
        residual × clock gate
        optional E8 residual:  d → 8 → soft-quantize to 240 roots → fold → d
        optional parity gate from Green / shell labels
        optional root-graph message passing
  → RMSNorm → tied LM head
```

RoPE is the default position code. The clock is a **layer-indexed** multi-scale gate, not a replacement for RoPE. Token-indexed clock features are available as an option (`clock_on_positions`).

## Geometry modules

All modules read frozen buffers built by `dihedral_llm.geometry`:

- `roots`: `(240, 8)` E₈ roots of length \(\sqrt{2}\)
- `gram`, `adjacency`
- `shell`: inner / outer after Elser–Sloane projection
- `green_parity`: median Green labels
- `icosian_coords`: projected 4-D coordinates, scaled to radii \(1\) and \(\varphi\)

### 1. Soft quantization (straight-through)

A linear map sends the residual stream to \(z \in \mathbb{R}^8\). Distances to all 240 roots give a temperature softmax

\[
w_i = \mathrm{softmax}_i\bigl(-\|z - r_i\|^2 / \tau\bigr), \qquad
\hat z = \sum_i w_i r_i.
\]

The mixed vector is

\[
z' = z + \alpha(\hat z - z).
\]

If `ste=True`, the forward value is \(z'\) while the backward pass treats the quantized branch as identity through \(z\) (straight-through). A second linear map returns to \(d_{\text{model}}\) and is added with a learned residual scale.

`quant_temperature` \(\tau\) and `quant_mix` \(\alpha\) are sweepable.

### 2. Geometric attention bias

Queries and keys are also projected to 8-D and softly assigned to roots. For tokens \(t, t'\),

\[
B_{t t'} =
\gamma_{\text{ip}} \frac{\langle \hat r_t, \hat r_{t'} \rangle}{2}
+ \gamma_{\text{shell}} \mathbf{1}[\text{shell}_t = \text{shell}_{t'}]
+ \gamma_{\text{parity}} \sigma_t \sigma_{t'}.
\]

The three \(\gamma\) values are learned per head and initialized from `geom_bias_scale`. The bias is added to the usual scaled dot-product scores **before** the causal mask. When `use_geom_attn_bias` is false, attention is ordinary SDPA / causal softmax.

This is intentionally different from Lila-E8’s per-head projection onto a single fixed root. Inner products of assigned roots use the Gram structure directly: adjacent roots contribute \(+1/2\), orthogonal roots \(0\), and antipodal roots \(-1\).

### 3. Clock gate and fold

Layer \(\ell\) (or position \(t\)) maps to clock step \(n = \ell \bmod 14\). The residual multiplier is

\[
g(n) = 1 + \beta\bigl(\kappa(n) - \bar\kappa\bigr), \qquad
\kappa(n) = \varphi^{-|D(n)-4|}.
\]

`clock_gate_scale` is \(\beta\). The gate is strongest on the 4-dimensional clock steps, matching the fold laboratory’s coupling peak.

If `use_fold` is true, the quantized 8-vector is multiplied coordinatewise by the Theory III weights: \(D(n)\) coordinates keep weight 1, the others are scaled by \(\varphi^{-(8-D(n))}\). The default window is the certified peak window when \(D=4\) (coordinates 3–6) and otherwise the first \(D(n)\) coordinates.

### 4. Parity gate

Nearest-root assignment supplies a Green sign \(\sigma\) and a shell bit. A small MLP maps \((\sigma, \text{shell}, G)\) to a channel-wise gate on the residual stream. Strength is `parity_gate_scale`. This is a nonlinearity conditioned on discrete labels, not a quaternion Julia iteration of the hidden state (that iteration is reserved for the frozen root labels, where it is numerically stable).

An optional quaternion square map on the 4-D projection of \(\hat z\) is available as `use_quat_nonlinearity`. It is off by default: unrestricted \(q \mapsto q^2 + C(\varphi)\) is expansive.

### 5. Root-graph message passing

Each token is hard-assigned to its nearest root. Tokens are pooled by root index, messages are mixed by the frozen 56-regular adjacency matrix, and the mixed root state is scattered back. Cost is \(O(B T \cdot 240)\) for the assignment plus a \(240 \times 240\) multiply, which is cheap next to attention at \(T \le 1024\). Off by default (`use_graph_mp`) because it is the most speculative bias.

### 6. Model B later-ladder modules

Model A configs leave `use_ladder` false. Model B (`configs/tiny_model_b.yaml`) keeps the founding stack and adds frozen later-ladder buffers:

- \(\chi\) and the 16 crossings as extra attention-bias terms
- same-sign message passing on \(A_+\) and \(A_-\)
- 600-cell message passing on the 720-edge graph, with the 112/8 frame mark
- a mass-preserving cycle of the certified window \(e_3..e_6\)
- a hinge gate from the 64/56 matching
- a phonon/phason split of the 8-D residual
- clock-conditioned RoPE

These modules are described in `docs/MODEL_B.md`. They stay off unless `use_ladder` is true. Regge, Einstein, graviton, and market readings are not part of the forward path.

### 7. Optional residual auxiliary loss

If `residual_loss_weight > 0`, matched consecutive tokens contribute a penalty when their Green signs agree, weighted by the clock coupling. This is a training regularizer inspired by the fold residual \(\Psi\). It does not change the deficit \(\delta\).

## Baseline switch

`configs/tiny_baseline.yaml` sets:

```yaml
use_geometry: false
```

That flag forces every geometry submodule off, regardless of the individual booleans. Ablations can then turn modules on one at a time. See `docs/ABLATION.md`.

## Hugging Face compatibility

`DihedralConfig` subclasses `PretrainedConfig`. `DihedralForCausalLM` subclasses `PreTrainedModel` and `GenerationMixin`, implements `save_pretrained` / `from_pretrained`, and exposes `forward(..., labels=)` with a causal LM loss. The architecture is registered as `model_type = "dihedral_e8"`.

## Free-GPU constraints

- Sequence length 512 for the first runs; 1024 only on the medium config after a tiny run is stable
- fp16 autocast on CUDA, with a GradScaler
- Optional gradient checkpointing
- Micro-batches of 4–8 with accumulation to an effective batch of 32–64
- Checkpoints every N steps, including optimizer and scaler state, so Colab/Kaggle sessions can resume

## What success looks like

On TinyStories, a successful geometry run is one that, at equal tokens and equal parameters, shows at least one of:

- lower validation loss than the matched baseline
- lower repetition at 512–1024 generated tokens
- faster drop in validation loss over the first few thousand steps

A lower loss with a 2k vocab against a 10k-vocab public baseline is not evidence. Comparisons in this repo keep the tokenizer fixed.
