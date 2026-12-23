"""Icosians, Elser–Sloane projection, and the two concentric shells."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Dict, Tuple

import numpy as np

from .constants import PHI, SIGMA, TAU
from .e8 import cached_roots


def generate_unit_icosians() -> np.ndarray:
    """120 unit icosians as quaternions (w, x, y, z)."""
    pts = []
    seen = set()

    def add(w: float, x: float, y: float, z: float) -> None:
        key = tuple(round(v, 10) for v in (w, x, y, z))
        if key not in seen:
            seen.add(key)
            pts.append((w, x, y, z))

    for s in (1.0, -1.0):
        add(s, 0.0, 0.0, 0.0)
        add(0.0, s, 0.0, 0.0)
        add(0.0, 0.0, s, 0.0)
        add(0.0, 0.0, 0.0, s)

    for signs in product((-0.5, 0.5), repeat=4):
        add(*signs)

    # Even permutations of ½(0, ±1, ±φ⁻¹, ±φ)
    phi_inv = PHI - 1.0
    base = (0.0, 0.5, 0.5 * phi_inv, 0.5 * PHI)
    even_perms = (
        (0, 1, 2, 3),
        (0, 2, 3, 1),
        (0, 3, 1, 2),
        (1, 0, 3, 2),
        (1, 2, 0, 3),
        (1, 3, 2, 0),
        (2, 0, 1, 3),
        (2, 1, 3, 0),
        (2, 3, 0, 1),
        (3, 0, 2, 1),
        (3, 1, 0, 2),
        (3, 2, 1, 0),
    )
    for perm in even_perms:
        vals = [base[i] for i in perm]
        nonzero = [i for i, v in enumerate(vals) if v != 0.0]
        for signs in product((-1.0, 1.0), repeat=len(nonzero)):
            coords = list(vals)
            for idx, sgn in zip(nonzero, signs):
                coords[idx] *= sgn
            add(*coords)

    arr = np.array(pts, dtype=np.float64)
    if arr.shape != (120, 4):
        raise RuntimeError(f"expected 120 icosians, got {arr.shape}")
    norms = np.linalg.norm(arr, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-12):
        raise RuntimeError("unit icosians failed the radius-1 census")
    return arr


def elser_sloane_matrix() -> np.ndarray:
    """Orthogonal 8×8 Elser–Sloane frame Φ. Columns 0–3 span the 4-plane X."""
    H = 0.5 * np.array(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    eye = np.eye(4, dtype=np.float64)
    c = 1.0 / np.sqrt(4.0 + 2.0 * SIGMA)
    c_tilde = 1.0 / np.sqrt(4.0 + 2.0 * TAU)
    top = np.concatenate([c * (eye + SIGMA * H), c_tilde * (eye + TAU * H)], axis=1)
    bot = np.concatenate([c * (eye - SIGMA * H), c_tilde * (eye - TAU * H)], axis=1)
    phi_mat = np.concatenate([top, bot], axis=0)
    if not np.allclose(phi_mat.T @ phi_mat, np.eye(8), atol=1e-10):
        raise RuntimeError("Elser–Sloane frame is not orthogonal")
    return phi_mat


def project_roots_to_shells(roots: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray, float]:
    """Project E₈ roots to 4-D and scale so the inner shell has radius 1.

    Returns (coords_4d, shell_id, scale) where shell_id is 0 for the inner
    shell and 1 for the outer shell.
    """
    if roots is None:
        roots = cached_roots()
    frame = elser_sloane_matrix()
    raw = roots @ frame[:, :4]
    radii = np.linalg.norm(raw, axis=1)
    inner_radius = float(radii.min())
    scale = 1.0 / inner_radius
    coords = raw * scale
    scaled_radii = radii * scale
    # Two shells only, radii 1 and φ.
    shell = (scaled_radii > 0.5 * (1.0 + PHI)).astype(np.int64)
    return coords, shell, scale


@lru_cache(maxsize=1)
def cached_projection() -> Tuple[np.ndarray, np.ndarray, float]:
    coords, shell, scale = project_roots_to_shells()
    coords.setflags(write=False)
    shell.setflags(write=False)
    return coords, shell, scale


def verify_shells() -> Dict[str, object]:
    coords, shell, scale = cached_projection()
    radii = np.linalg.norm(coords, axis=1)
    inner = int((shell == 0).sum())
    outer = int((shell == 1).sum())
    return {
        "inner_count": inner,
        "outer_count": outer,
        "inner_radius_mean": float(radii[shell == 0].mean()),
        "outer_radius_mean": float(radii[shell == 1].mean()),
        "scale": float(scale),
        "phi": float(PHI),
    }
