# Research summary: Dihedral Core structures for a language-model prior

This note records the discrete-geometry objects taken from [dihedralcore.com](https://www.dihedralcore.com) (Donald Bugden’s Dihedral Core project) and from the public notes linked there. Those objects are used here as **architectural inductive biases**, not as physical claims. The source notes themselves draw that line: the clock is an index, the Green selector is a ranking, and the adjacency spectrum is a matrix attached to the root system.

Related transformer work is summarized at the end so the design can be compared honestly.

## 1. E₈ roots

The root system \(\Phi(E_8)\) consists of 240 vectors in \(\mathbb{R}^8\), each of Euclidean length \(\sqrt{2}\):

- 112 integer roots: permutations of \((\pm 1, \pm 1, 0^6)\)
- 128 half-integer roots: \((\pm\tfrac12)^8\) with an even number of minus signs

Inner products between distinct roots take values in \(\{1, 0, -1, -2\}\). Two roots are adjacent in the root graph when \(\langle \alpha, \beta \rangle = 1\) (angle \(60^\circ\)). The graph is 56-regular, with 6,720 edges and 60,480 triangles.

Certified linear-algebra facts, recomputed by `scripts/verify_geometry.py`:

| Object | Spectrum | Multiplicities |
| --- | --- | --- |
| Gram matrix \(G_{ij} = \langle r_i, r_j \rangle\) | \(60\) eight times, \(0\) otherwise | rank 8 |
| Adjacency \(A\) | \(56, 28, 8, -2, -4\) | \(1, 8, 35, 112, 84\) |

The site records the same Gram and adjacency spectra, and notes that any signing of the vertices leaves the adjacency spectrum unchanged. Parity labels change the **same-sign subgraph**, not the full adjacency operator.

## 2. Orthogonal projection to two icosian shells

An Elser–Sloane orthogonal projection \(\pi: \mathbb{R}^8 \to \mathbb{R}^4\), with the image identified with the quaternions \(\mathbb{H}\), sends the 240 roots onto two concentric shells:

\[
\pi(\Phi(E_8)) = \mathcal{I}_0 \cup \varphi \mathcal{I}_0
\]

- \(\mathcal{I}_0\): 120 unit icosians, vertices of the 600-cell, radius \(1\)
- \(\varphi \mathcal{I}_0\): the same 120 points scaled by the golden ratio \(\varphi = (1+\sqrt{5})/2\), radius \(\varphi\)

The icosians are the unit quaternions

\[
(\pm 1,0,0,0),\quad
\tfrac12(\pm 1,\pm 1,\pm 1,\pm 1),\quad
\text{even permutations of }\tfrac12(0,\pm 1,\pm\varphi^{-1},\pm\varphi).
\]

The shell counts 120 and 120 are counts of the binary icosahedral group. They are not a theorem of any dynamical test. After scaling the Elser–Sloane image so the inner radius is 1, the outer radius is \(\varphi\), and the inner shell’s pairwise-distance histogram matches the generated icosian set.

The projection used in this repository is the Elser–Sloane matrix from *A highly symmetric four-dimensional quasicrystal* (J. Phys. A, 1987), with

\[
H = \tfrac12\begin{pmatrix}-1&-1&-1&-1\\ 1&-1&-1&1\\ 1&1&-1&-1\\ 1&-1&1&-1\end{pmatrix}.
\]

## 3. Quaternionic quadratic map and Green parity

Theory I defines

\[
q \mapsto q^2 + C(\varphi), \qquad
C(\varphi) = \tfrac12(\varphi + i + \varphi^{-1} j), \qquad
|C(\varphi)| = 1.
\]

The escape radius of this map is exactly \(\varphi\). The Green’s potential is

\[
G(q) = \lim_{n\to\infty} 2^{-n}\log^+ |f^n(q)|.
\]

The public selector ranks the 240 values \(G(\pi(\alpha))\) and splits at the median, producing labels \(\sigma(\alpha) \in \{-1,+1\}\) with \(\sum_\alpha \sigma(\alpha) = 0\). Computational status recorded on the site and recovered by this codebase:

- Every one of the 240 projected orbits passes radius \(\varphi\).
- A finite Green approximant agrees with the two shells on **224 of 240** roots. The 16 exceptions are the 8 unit icosians with largest \(|q^2+C|^2\) and the 8 length-\(\varphi\) points with smallest \(|f^2(q)|^2\).
- Depths 8 through 32 give the same median split. The certified gap at depth 8 is about \(0.002689\).
- The Green ranking is not a pure radial sort.
- On the root graph, Green labels have edge correlation \(+3/28\). A balanced shuffle expects \(-1/239\).
- The Green same-sign subgraph has 3,720 edges. Antiphase has 3,728.

The selector note is explicit: a median split of 240 untied values has size 120 for any ranking. Agreement with the shells is an observation, not a proved recovery.

In the language model, Green labels and shell membership are **fixed buffers** attached to the 240 roots. They bias attention and optional parity gates. They are not trained targets.

## 4. Dimensional clock

Theory II defines the 14-step clock

\[
D(n) = 8 - \bigl|(n \bmod 14) - 7\bigr|,
\]

which cycles

\[
1,2,3,4,5,6,7,8,7,6,5,4,3,2.
\]

The golden-ratio scale is

\[
\lambda(n) = \varphi^{(-1)^n D(n)}.
\]

At the apex, \(\lambda(7) = \varphi^{-8}\). Theory IV keeps \(D(n)\) and allows a variable base \(\alpha\) in place of \(\varphi\); the published certificates stay at \(\alpha = \varphi\).

A coupling used by the fold laboratory peaks at the 4-dimensional steps:

\[
\kappa(n) = \varphi^{-|D(n)-4|}.
\]

It is largest at \(n=3\) and \(n=11\), where \(D=4\), and smallest at the 8-dimensional apex.

## 5. Lattice folding and residual rules

Theory III opens a window of \(D(n)\) consecutive coordinates. Those coordinates keep weight 1. The remaining coordinates are multiplied by

\[
\varphi^{-(8-D(n))}.
\]

The fold preserves the 240-root census. It produces a cross-section, not a deletion of roots. One period has 14 steps and 13 distinct windows; steps 3 and 11 coincide. Both peaks open coordinates 3, 4, 5, and 6 (1-based). Those four coordinates carry squared length 240 of the total 480.

The classical tetrahedral deficit is

\[
\delta = 2\pi - 5\arccos(1/3) \approx 7.356^\circ,
\]

with twist \(|\Delta\theta| = \delta/5 \approx 1.471^\circ\). Each parity sign carries \(+\Delta\theta\) or \(-\Delta\theta\). Residual rules used as optional regularizers:

| Labeling on a matching | Residual |
| --- | --- |
| Opposite signs on every matched pair | \(0\) |
| Same signs | leftover \(|\Delta\theta|\) |
| Balanced random labeling | mean \((119/239)\,|\Delta\theta|\) |
| Green median on the certificate matching | coefficient \(8/15\) |
| Green median on the laboratory matching | coefficient \(1/2\) |

The restoring term in the laboratory is

\[
F(n) = -\varphi^{-|D(n)-4|}\,\Psi,
\]

where \(\Psi\) is the fraction of twist left uncancelled. Opposite signs can drive the matching residual to zero. They do not close \(\delta\), and the root graph’s 60,480 triangles make a globally opposite-signed labeling impossible.

These residual rules enter the model only as optional auxiliary losses or gates. They are combinatorial facts about labeled matchings, not a claim that a transformer is a Regge calculus.

## 6. CAR receipts

Dihedral Verify packages computational artifacts as SHA-256 content-addressable receipts (`.car.json`). This repository writes an analogous run receipt after training or evaluation: hashes of the config, metrics, and checkpoint files. A receipt records provenance. It does not certify model quality.

## 7. Related work: Sovereign-Lila-E8

[Sovereign-Lila-E8](https://github.com/SPUTNIKAI/sovereign-lila-e8) (Kornienko, 2026; AGPLv3) is the closest public E₈ transformer:

- Soft quantization of 8-D projections onto the 240 roots, with a straight-through mix.
- A geometric attention bias that projects each head’s first eight query/key coordinates onto a fixed root.
- Optional residual E₈ projection; an experimental graph resonator at inference.
- Reported TinyStories run: ~40M parameters, vocab 2048, context 512, train loss ~0.37, validation ~0.44–0.53, coherent generation through the training window and longer samples without a hard loop. Ablating the geometric bias raised validation loss by about 0.007–0.022.

Those numbers are **not** a matched comparison against this project. Vocab size, tokenizer, baseline definition, and training budget all move TinyStories loss. Lila’s geometric bias is also a different operator from the one used here: it is a per-head rank-1 product along a chosen root, whereas Dihedral-E8 builds bias from assigned-root inner products, shell agreement, and Green parity.

This project treats Lila as prior art for “soft E₈ quantization + attention bias on a small TinyStories transformer,” and adds the Dihedral Core structures that Lila does not use: icosian shells, Green parity, the 14-step clock, folding weights, residual gates, and the root-graph adjacency prior.

## 8. Later-ladder objects

The public site continues past the founding clock and fold. Counts recovered by `scripts/verify_geometry.py` and used only as Model B biases:

| Object | Count |
| --- | --- |
| Coordinate charge \(\chi\) disagrees with Green / shell / product | 120 / 120 / 120 |
| Green–shell crossings | 16 = 8 inner-high + 8 outer-low |
| Certificate matching | 120 adjacent hinges, 64 curvature / 56 voltage |
| Window cycle on \(e_3..e_6\) | keeps 176 Green labels, flips 64 |
| 600-cell Green edges | 644 same / 76 opposite |
| Metric frame | 112 majority rank 10; 8 minority rank 4 |
| Clock window vs Elser–Sloane plane | angles \(13.283^\circ, 58.283^\circ, 58.283^\circ, 76.717^\circ\); phonon \(0.388197\) |

The site writes that window as 0-based \(e_3..e_6\). Model A’s fold still uses the 1-based reading already frozen in `clock.py`. Model B’s later modules use the certified 0-based window. See `docs/MODEL_B.md`.

Theories XIX–XXVI and Notes 19–27 refuse the Maxwell, quantum, and continuum-Einstein doors. Those refusals stay in force here: Model B does not train a Regge action, a graviton head, or a market signal.

## 9. What is in scope for the model

Used as inductive bias:

- 240 roots, Gram matrix, adjacency, spectrum
- Elser–Sloane shells and Green labels
- Clock \(D(n)\), scale \(\lambda(n)\), coupling \(\kappa(n)\)
- Folding weights and optional residual penalty
- Model B: \(\chi\), crossings, same-sign graphs, matching hinges, 600-cell graph, window cycle, phonon/phason split
- CAR-style run receipts

Left out of the training objective:

- Physical readings of the clock, deficit, or Regge attachments
- Claims that geometry implies a specific validation loss
- Any identification of Green labels with a learned semantic class
- Capital Arena / Series M ranking tables

The experimental question is empirical: under a matched tokenizer, width, depth, data, and step budget, do Model A or Model B improve sample efficiency, validation loss, or long-sample repetition relative to the vanilla decoder, and does Model B beat Model A?
