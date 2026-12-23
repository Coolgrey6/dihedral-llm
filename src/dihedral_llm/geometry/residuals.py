"""Dihedral-deficit residual rules used as optional training signals."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .constants import DEFICIT, TWIST
from .e8 import cached_adjacency
from .green import cached_green_labels, edge_correlation


def pair_residual(sign_a: int, sign_b: int) -> float:
    """Opposite signs cancel the twist; same signs leave |Δθ|."""
    if sign_a == 0 or sign_b == 0:
        raise ValueError("parity signs must be ±1")
    return 0.0 if sign_a != sign_b else float(TWIST)


def matching_residual(labels: np.ndarray, pairs: np.ndarray) -> float:
    """Mean residual on a matching of shape (k, 2)."""
    if pairs.size == 0:
        return 0.0
    vals = [pair_residual(int(labels[i]), int(labels[j])) for i, j in pairs]
    return float(np.mean(vals))


def random_matching_mean_residual() -> float:
    """Balanced random labeling: (119/239) |Δθ|."""
    return float((119.0 / 239.0) * TWIST)


def uncancelled_fraction(labels: np.ndarray, adjacency: np.ndarray | None = None) -> float:
    """Ψ: fraction of root-graph edges whose endpoints have the same sign."""
    if adjacency is None:
        adjacency = cached_adjacency()
    ii, jj = np.where(np.triu(adjacency, 1) > 0)
    same = labels[ii] == labels[jj]
    return float(same.mean())


def restoring_force(n: int, labels: np.ndarray) -> float:
    """F(n) = −φ^{−|D(n)−4|} Ψ, using the full-graph uncancelled fraction."""
    from .clock import clock_coupling

    psi = uncancelled_fraction(labels)
    return float(-clock_coupling(n) * psi)


def residual_report() -> Dict[str, float]:
    _, labels = cached_green_labels()
    return {
        "deficit_rad": float(DEFICIT),
        "deficit_deg": float(np.degrees(DEFICIT)),
        "twist_rad": float(TWIST),
        "twist_deg": float(np.degrees(TWIST)),
        "green_edge_correlation": edge_correlation(labels),
        "green_uncancelled_fraction": uncancelled_fraction(labels),
        "random_mean_residual": random_matching_mean_residual(),
        "green_psi_note": "Green labels leave a positive same-sign fraction; triangles obstruct a global antiphase.",
    }
