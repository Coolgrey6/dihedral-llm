"""Quaternionic quadratic map, Green potential, and median parity labels."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from .constants import C_PHI, PHI
from .e8 import cached_adjacency, cached_roots
from .icosians import cached_projection


def quat_square(q: np.ndarray) -> np.ndarray:
    """Hamilton square of quaternions stored as (..., 4) arrays (w, x, y, z)."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    out = np.stack(
        [w * w - x * x - y * y - z * z, 2.0 * w * x, 2.0 * w * y, 2.0 * w * z],
        axis=-1,
    )
    return out


def quat_step(q: np.ndarray, c: Tuple[float, float, float, float] = C_PHI) -> np.ndarray:
    return quat_square(q) + np.asarray(c, dtype=np.float64)


def green_potential(points: np.ndarray, depth: int = 32, escape: float = 50.0) -> np.ndarray:
    """Finite Green approximant G(q) ≈ 2^{-n} log⁺ |f^n(q)|.

    Matches the public Dihedral Core implementation: escape at radius 50,
    otherwise log |q| / 2^depth when the final radius exceeds 1.
    """
    q = np.array(points, dtype=np.float64, copy=True)
    if q.ndim == 1:
        q = q[None, :]
    n_pts = q.shape[0]
    g = np.zeros(n_pts, dtype=np.float64)
    done = np.zeros(n_pts, dtype=bool)
    c = np.asarray(C_PHI, dtype=np.float64)
    for n in range(depth):
        radii = np.linalg.norm(q, axis=1)
        escaped = (~done) & (radii > escape)
        if np.any(escaped):
            g[escaped] = np.log(radii[escaped]) / (2.0 ** n)
            done |= escaped
        # Advance only unfinished orbits; escaped points stay put.
        if np.any(~done):
            q[~done] = quat_square(q[~done]) + c
        if np.all(done):
            break
    radii = np.linalg.norm(q, axis=1)
    remain = ~done
    if np.any(remain):
        final = radii[remain]
        g[remain] = np.where(final > 1.0, np.log(np.maximum(final, 1.0)) / (2.0 ** depth), 0.0)
    return g


def median_parity(values: np.ndarray) -> np.ndarray:
    """Split 240 untied values at the median: low half −1, high half +1."""
    order = np.argsort(values, kind="mergesort")
    labels = np.ones(values.shape[0], dtype=np.int64)
    half = values.shape[0] // 2
    labels[order[:half]] = -1
    return labels


def green_threshold() -> float:
    """G(φ⁻¹) on the real axis, the threshold named in the selector note."""
    seed = np.array([[PHI - 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    return float(green_potential(seed, depth=32)[0])


@lru_cache(maxsize=1)
def cached_green_labels(depth: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    coords, shell, _ = cached_projection()
    potential = green_potential(coords, depth=depth)
    labels = median_parity(potential)
    potential.setflags(write=False)
    labels.setflags(write=False)
    return potential, labels


def edge_correlation(labels: np.ndarray, adjacency: np.ndarray | None = None) -> float:
    if adjacency is None:
        adjacency = cached_adjacency()
    ii, jj = np.where(np.triu(adjacency, 1) > 0)
    return float((labels[ii] * labels[jj]).mean())


def same_sign_edge_count(labels: np.ndarray, adjacency: np.ndarray | None = None) -> int:
    if adjacency is None:
        adjacency = cached_adjacency()
    ii, jj = np.where(np.triu(adjacency, 1) > 0)
    return int((labels[ii] * labels[jj] > 0).sum())


def verify_green_selector(depth: int = 32) -> Dict[str, object]:
    coords, shell, _ = cached_projection()
    potential, labels = cached_green_labels(depth)
    shell_labels = np.where(shell == 0, -1, 1)
    agreement = int((labels == shell_labels).sum())
    order = np.argsort(potential, kind="mergesort")
    gap = float(potential[order[120]] - potential[order[119]])
    # Orbit passage through radius φ, matching the public observation.
    passed = 0
    c = np.asarray(C_PHI, dtype=np.float64)
    for q0 in coords:
        q = q0.copy()
        hit = np.linalg.norm(q) > PHI
        for _ in range(depth):
            q = quat_square(q) + c
            if np.linalg.norm(q) > PHI:
                hit = True
                break
        passed += int(hit)
    return {
        "depth": depth,
        "shell_agreement": agreement,
        "median_gap": gap,
        "edge_correlation": edge_correlation(labels),
        "same_sign_edges": same_sign_edge_count(labels),
        "label_sum": int(labels.sum()),
        "orbits_passing_phi": passed,
        "potential_min": float(potential.min()),
        "potential_max": float(potential.max()),
        "threshold_G_phi_inv": green_threshold(),
        "n_roots": int(cached_roots().shape[0]),
    }
