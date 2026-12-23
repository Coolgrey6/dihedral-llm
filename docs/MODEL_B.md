# Model B: full-ladder discrete biases

Model A (`configs/tiny_geometry.yaml` and the matching small/medium geometry configs) stays the founding stack: E₈ roots, Elser–Sloane shells, Green parity, the 14-step clock, and Theory III folding.

Model B keeps that stack and adds later **discrete** objects from Theories IV–XVIII, Notes 04–27, and the Series S probes that passed a countable check. The extra objects are inductive biases. They are not a training target, a physical force, or a market signal.

The comparison is Baseline vs Model A vs Model B, with the same tokenizer, width, depth, data, and step budget.

## What was read

The design uses the public ladder on [dihedralcore.com](https://www.dihedralcore.com):

- Theories I–III: selector, clock, fold (already in Model A)
- Theories IV–VII: variable base \(\alpha\), open clock dials, combined dials, numeric feed
- Theories VIII–XII: deficit emitter, matching source, hinge split 64/56
- Theories XIII–XVIII: half-mass window, voltage charge \(Q_e\), same-sign operator, supplied \(\chi\), 600-cell bridge, \(\Sigma(600\text{-cell})\) census
- Theories XIX–XXVI: Hessian / Ward / phonon–phason / defect certificates, used only as discrete counts
- Series S1–S9: wave clocks, spin rematch, 600-cell breathing, N3 fragility, Magic Star census
- Notes 04–29 and the founding clock/fold papers

Regge stationarity, Einstein recovery, graviton spectra, Gauge Freedom bridges, and Capital Arena tables stay in the research notes. They do not enter the loss.

## Coordinate indexing

The site writes the clock window as \(W = \mathrm{span}(e_3,e_4,e_5,e_6)\) in **0-based** axes. That window recovers:

- principal angles \(13.283^\circ, 58.283^\circ, 58.283^\circ, 76.717^\circ\) against the Elser–Sloane plane
- phonon fraction \(0.388197\)
- cycle \(e_3\to e_4\to e_5\to e_6\to e_3\) flipping 64 Green labels

Model A’s fold still opens 1-based coordinates 3–6 (0-based indices 2–5). That default is unchanged. Model B’s later-ladder modules use the certified 0-based window \(e_3..e_6\).

## Objects that become Model B modules

| Object | Certificate | Model B use |
| --- | --- | --- |
| Coordinate charge \(\chi\) | \(\pm 1\) on 120/120 roots; disagrees with Green, shell, and their product on 120 roots | Extra attention-bias term and hinge-gate feature |
| 16 crossings | Green disagrees with shells on 16 roots (8 inner-high + 8 outer-low) | Crossing-agreement attention bias |
| Same-sign graphs \(A_+\), \(A_-\) | 3,720 same-sign edges; 1,860 in each Green class | Message passing on the two same-sign components |
| Certificate matching \(M_{120}\) | 120 adjacent pairs; 64 curvature / 56 voltage hinges | Hinge gate: curvature vs voltage, \(Q_e\) |
| 600-cell graph | 120 vertices, 720 edges, Green census 644/76 on outer-shell labels | Message passing on the 600-cell |
| Window cycle | Exact root isometry; keeps 176 Green labels, flips 64 | Mass-preserving cycle of \(e_3..e_6\) after the 8-D projection |
| Phonon / phason split | \(W \cap E_\parallel = \{0\}\); phonon \(0.388197\), phason \(0.611803\) | Split the 8-D residual into \(E_\parallel\) and \(E_\perp\) |
| Clock-conditioned RoPE | \(\kappa(n)=\varphi^{-\lvert D(n)-4\rvert}\) peaks at steps 3 and 11 | Scale rotary frequencies by the layer clock |
| 112/8 metric frame | 8 minority 600-cell vertices span rank 4; 112 majority span rank 10 | Frozen buffer; used as a vertex feature in 600-cell passing |

## Objects kept as research context only

These stay in `docs/RESEARCH.md` and the verifier. They are not layers:

- Variable base \(\alpha\) and open clock peak/floor/period (Theories IV–VII). Certificates remain \(\alpha=\varphi\), peak 8, period 14. Model B keeps those defaults. `clock_base` is a dial, not a second trained geometry.
- Deficit \(\delta\), twist \(\lvert\Delta\theta\rvert\), and Regge proxies (Theories VIII–XII). Optional residual loss already exists on Model A and stays off by default.
- Hilbert rule \([N,P]\neq 0\) on the window (Theory XVI). The cycle module uses the permutation; it does not add a quantum Hamiltonian.
- 3D / 4D Regge stationary points, Hessian spectra, Hartle–Sorkin Ward checks, graviton notes (Theories XVII–XX, Notes 20, 24, 25, 27).
- Series S1 wave clocks, S2 continuous spin, S5 open ray, S7–S9 probes. `use_wave_clock` can swap the triangle for the S1 sine family; it is off in the default Model B configs.
- N3 keeper algebra (48 keepers, not a subgroup). Counted by the verifier, not used as a gate.
- Magic Star \(27/\overline{27}\) census, \(\chi_5(p)\) splitting, Capital Arena / Series M tables.

## Default Model B flags

`configs/tiny_model_b.yaml` turns on the founding Model A stack plus:

```yaml
use_ladder: true
use_chi_bias: true
use_crossing_bias: true
use_same_sign_mp: true
use_cell600_mp: true
use_window_cycle: true
use_hinge_gate: true
use_phonon_split: true
use_clock_rope: true
use_wave_clock: false
```

`use_geometry: false` still recovers the vanilla baseline. Model A configs omit the ladder keys, so those flags stay false and Model A parameter counts stay unchanged.

## Honesty bounds

- A lower TinyStories loss for Model B is an empirical result about these biases. It is not evidence for a physical reading of E₈.
- Green labels, \(\chi\), and \(Q_e\) are frozen combinatorial signs. They are not learned semantic classes and not electric charge.
- The 600-cell module uses the discrete 720-edge graph and the 644/76 census. It does not run a Regge action.
- Series S wave clocks remain exploratory. Turn `use_wave_clock` on only as an ablation.

## Parameter counts (8k vocab)

| Config | Role | Parameters |
| --- | --- | --- |
| `tiny_baseline` | vanilla | 22,026,624 |
| `tiny_geometry` | Model A | 23,344,664 |
| `tiny_model_b` | Model B | 29,436,544 |
| `small_model_b` | Model B | 62,430,116 |
| `medium_model_b` | Model B | 74,077,176 |

Model A counts are unchanged from the founding configs. Model B stays inside the 20–80M free-GPU band.

## How to run the three-way comparison

```bash
python scripts/verify_geometry.py
python scripts/count_params.py --config configs/tiny_baseline.yaml
python scripts/count_params.py --config configs/tiny_geometry.yaml
python scripts/count_params.py --config configs/tiny_model_b.yaml

python scripts/train.py --config configs/tiny_baseline.yaml
python scripts/train.py --config configs/tiny_geometry.yaml
python scripts/train.py --config configs/tiny_model_b.yaml

python scripts/compare_runs.py \
  --baseline runs/tiny_baseline/history.json \
  --model-a runs/tiny_geometry/history.json \
  --model-b runs/tiny_model_b/history.json
```
