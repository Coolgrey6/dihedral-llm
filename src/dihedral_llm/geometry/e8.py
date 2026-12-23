"""E₈ root system, Gram matrix, and root-graph adjacency."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations, product
from typing import Dict, Tuple

import numpy as np

from .constants import N_ROOTS, ROOT_DIM, ROOT_LENGTH


def generate_e8_roots() -> np.ndarray:
    """Return the 240 roots as a float64 array of shape (240, 8).

    Integer family: permutations of (±1, ±1, 0^6) — 112 roots.
    Half-integer family: (±1/2)^8 with an even number of minus signs — 128 roots.
    """
    roots = []
    for i, j in combinations(range(ROOT_DIM), 2):
        for si, sj in product((-1.0, 1.0), repeat=2):
            v = np.zeros(ROOT_DIM, dtype=np.float64)
            v[i] = si
            v[j] = sj
            roots.append(v)
    for signs in product((-0.5, 0.5), repeat=ROOT_DIM):
        if sum(1 for s in signs if s < 0) % 2 == 0:
            roots.append(np.array(signs, dtype=np.float64))
    arr = np.stack(roots, axis=0)
    if arr.shape != (N_ROOTS, ROOT_DIM):
        raise RuntimeError(f"expected {(N_ROOTS, ROOT_DIM)} roots, got {arr.shape}")
    norms = np.linalg.norm(arr, axis=1)
    if not np.allclose(norms, ROOT_LENGTH, atol=1e-12):
        raise RuntimeError("E8 roots failed the length-√2 census")
    # Deterministic order: lexicographic on rounded coordinates.
    order = np.lexsort(np.round(arr, 8).T[::-1])
    return arr[order]


def gram_matrix(roots: np.ndarray) -> np.ndarray:
    return roots @ roots.T


def adjacency_matrix(roots: np.ndarray, atol: float = 1e-8) -> np.ndarray:
    """Root graph: adjacent when the inner product equals 1."""
    gram = gram_matrix(roots)
    adj = (np.abs(gram - 1.0) < atol).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    return adj


def spectrum_multiplicities(matrix: np.ndarray, decimals: int = 6) -> Dict[float, int]:
    evals = np.linalg.eigvalsh(matrix)
    rounded = np.round(evals, decimals)
    values, counts = np.unique(rounded, return_counts=True)
    return {float(v): int(c) for v, c in zip(values, counts)}


@lru_cache(maxsize=1)
def cached_roots() -> np.ndarray:
    roots = generate_e8_roots()
    roots.setflags(write=False)
    return roots


@lru_cache(maxsize=1)
def cached_gram() -> np.ndarray:
    gram = gram_matrix(cached_roots())
    gram.setflags(write=False)
    return gram


@lru_cache(maxsize=1)
def cached_adjacency() -> np.ndarray:
    adj = adjacency_matrix(cached_roots())
    adj.setflags(write=False)
    return adj


def verify_e8_census() -> Dict[str, object]:
    """Exact census used by tests and the geometry verifier."""
    roots = cached_roots()
    gram = cached_gram()
    adj = cached_adjacency()
    degrees = adj.sum(axis=1)
    gram_spec = spectrum_multiplicities(gram)
    adj_spec = spectrum_multiplicities(adj)
    return {
        "n_roots": int(roots.shape[0]),
        "length_min": float(np.linalg.norm(roots, axis=1).min()),
        "length_max": float(np.linalg.norm(roots, axis=1).max()),
        "degree_min": float(degrees.min()),
        "degree_max": float(degrees.max()),
        "n_edges": int(adj.sum() / 2),
        "gram_spectrum": gram_spec,
        "adjacency_spectrum": adj_spec,
        "gram_rank": int(np.linalg.matrix_rank(gram, tol=1e-8)),
    }


def expected_adjacency_spectrum() -> Dict[float, int]:
    return {56.0: 1, 28.0: 8, 8.0: 35, -2.0: 112, -4.0: 84}


def expected_gram_spectrum() -> Dict[float, int]:
    return {0.0: 232, 60.0: 8}
